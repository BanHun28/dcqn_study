# Deep Convolutional Q-Learning for Pac-Man
# 딥 컨볼루션 Q-러닝을 사용한 팩맨 게임 학습
# 
# DQN과 DCQN의 차이점:
# 1. DQN (Deep Q-Network): 완전 연결 레이어(FC)만 사용하여 상태를 처리
#    - 입력: 1차원 벡터 형태의 상태 (예: 게임 상태를 평탄화한 배열)
#    - 구조: 입력층 -> FC 레이어들 -> 출력층
#    - 단점: 이미지와 같은 고차원 입력에서 공간적 정보를 잃어버림
#
# 2. DCQN (Deep Convolutional Q-Network): 컨볼루션 레이어를 추가하여 이미지 처리
#    - 입력: 2D/3D 이미지 형태의 상태 (예: 게임 화면 스크린샷)
#    - 구조: 입력층 -> Conv 레이어들 -> FC 레이어들 -> 출력층
#    - 장점: 이미지의 공간적 특징(패턴, 엣지, 객체)을 효과적으로 추출
#    - CNN의 특성상 이미지 인식 작업에 매우 효과적

# Part 0 - Installing the required packages and importing the libraries
# 파트 0 - 필요한 패키지 설치 및 라이브러리 임포트

# Installing Gymnasium
# Gymnasium 설치 (OpenAI Gym의 유지보수된 포크 버전)

# !pip install gymnasium
# !pip install "gymnasium[atari, accept-rom-license]"  # Atari 게임 환경과 ROM 라이센스 자동 수락
# !apt-get install -y swig  # Box2D 물리 엔진을 위한 SWIG 설치
# !pip install gymnasium[box2d]  # Box2D 물리 엔진 기반 환경 설치

# Importing the libraries
# 필요한 라이브러리들을 임포트

import os  # 운영체제 관련 기능 사용
import random  # 랜덤 숫자 생성 (epsilon-greedy 정책에서 사용)
import numpy as np  # 수치 연산을 위한 라이브러리
import torch  # PyTorch 딥러닝 프레임워크
import torch.nn as nn  # PyTorch의 신경망 모듈
import torch.optim as optim  # PyTorch의 최적화 알고리즘들
import torch.nn.functional as F  # PyTorch의 함수형 인터페이스 (활성화 함수 등)
from collections import deque  # 고정 크기 큐 (리플레이 버퍼에 사용)
from torch.utils.data import DataLoader, TensorDataset  # 데이터 로딩 유틸리티

# Part 1 - Building the AI
# 파트 1 - AI 구축하기

# Creating the architecture of the Neural Network
# 신경망 아키텍처 생성

class Network(nn.Module):  # nn.Module을 상속받아 PyTorch 신경망 클래스 정의
    
    def __init__(self, action_size, seed = 42):  # 생성자: action_size는 가능한 행동의 수, seed는 재현가능성을 위한 랜덤 시드
        super(Network, self).__init__()  # 부모 클래스(nn.Module)의 생성자 호출
        self.seed = torch.manual_seed(seed)  # 랜덤 시드 설정 (결과 재현을 위해)
        
        # 첫 번째 컨볼루션 레이어: 3채널(RGB) 입력을 32개의 특징 맵으로 변환
        # kernel_size=8: 8x8 크기의 필터 사용
        # stride=4: 필터를 4픽셀씩 이동시키며 적용 (이미지 크기를 1/4로 축소)
        # Conv2d를 사용하는 이유: 이미지의 지역적 패턴(팩맨, 유령, 벽 등)을 감지
        self.conv1 = nn.Conv2d(3, 32, kernel_size = 8, stride = 4)
        # 배치 정규화: 학습을 안정화하고 속도를 높임
        # BatchNorm2d를 사용하는 이유: 각 레이어의 출력을 정규화하여 gradient vanishing/exploding 문제 완화
        # BatchNorm2d의 동작 원리:
        # - 학습 모드: 현재 미니배치의 평균과 분산으로 정규화
        # - 평가 모드: 학습 중 누적된 전체 데이터의 평균과 분산으로 정규화
        # 이는 eval()과 train() 모드 전환이 중요한 이유 중 하나
        self.bn1 = nn.BatchNorm2d(32)
        
        # 두 번째 컨볼루션 레이어: 32개 특징을 64개로 확장
        # kernel_size=4, stride=2로 이미지 크기를 다시 1/2로 축소
        self.conv2 = nn.Conv2d(32, 64, kernel_size = 4, stride = 2)
        self.bn2 = nn.BatchNorm2d(64)
        
        # 세 번째 컨볼루션 레이어: 64개 특징 유지
        # kernel_size=3, stride=1로 이미지 크기는 거의 유지하면서 특징 추출
        self.conv3 = nn.Conv2d(64, 64, kernel_size = 3, stride = 1)
        self.bn3 = nn.BatchNorm2d(64)
        
        # 네 번째 컨볼루션 레이어: 64개 특징을 128개로 확장
        self.conv4 = nn.Conv2d(64, 128, kernel_size = 3, stride = 1)
        self.bn4 = nn.BatchNorm2d(128)
        
        # 완전 연결 레이어들 (Fully Connected Layers)
        # 10x10x128: 컨볼루션 후 예상되는 특징 맵 크기
        self.fc1 = nn.Linear(10 * 10 * 128, 512)  # 첫 번째 FC: 12800 -> 512
        self.fc2 = nn.Linear(512, 256)  # 두 번째 FC: 512 -> 256
        self.fc3 = nn.Linear(256, action_size)  # 출력층: 256 -> 행동 개수 (각 행동의 Q값)
    
    def forward(self, state):  # 순전파 함수: 입력 상태를 받아 각 행동의 Q값을 출력
        # 첫 번째 컨볼루션 블록: Conv -> BatchNorm -> ReLU
        # F.relu를 사용하는 이유: 비선형성을 추가하여 복잡한 패턴 학습 가능
        # ReLU는 음수를 0으로 만들어 sparse representation 생성 (계산 효율성 증가)
        x = F.relu(self.bn1(self.conv1(state)))
        # 두 번째 컨볼루션 블록
        x = F.relu(self.bn2(self.conv2(x)))
        # 세 번째 컨볼루션 블록
        x = F.relu(self.bn3(self.conv3(x)))
        # 네 번째 컨볼루션 블록
        x = F.relu(self.bn4(self.conv4(x)))
        
        # 텐서를 1차원으로 평탄화 (Flatten)
        # x.size(0)는 배치 크기, -1은 나머지 차원을 자동 계산
        # view를 사용하는 이유: Conv 레이어의 3D 출력을 FC 레이어의 1D 입력으로 변환
        # 이 과정이 DCQN의 핵심: CNN으로 특징 추출 후 FC로 Q값 계산
        x = x.view(x.size(0), -1)
        
        # 완전 연결 레이어들 통과
        x = F.relu(self.fc1(x))  # 첫 번째 FC + ReLU
        x = F.relu(self.fc2(x))  # 두 번째 FC + ReLU
        return self.fc3(x)  # 마지막 FC (활성화 함수 없음, Q값 출력)

# Part 2 - Training the AI
# 파트 2 - AI 학습하기

# Setting up the environment
# 환경 설정

import gymnasium as gym  # Gymnasium 라이브러리 임포트
import ale_py  # Arcade Learning Environment 라이브러리

# ALE 환경을 Gymnasium에 등록 (필수!)
# 이 단계를 거치지 않으면 'Namespace ALE not found' 오류 발생
gym.register_envs(ale_py)

# MsPacman 환경 생성
# ALE/MsPacman-v5: Arcade Learning Environment의 최신 버전 팩맨 환경
# render_mode=None: 학습 중 렌더링 비활성화로 속도 향상
env = gym.make('ALE/MsPacman-v5', render_mode=None)
state_shape = env.observation_space.shape  # 관찰 공간의 형태 (높이, 너비, 채널)
state_size = env.observation_space.shape[0]  # 상태의 첫 번째 차원 크기
number_actions = env.action_space.n  # 가능한 행동의 개수
print('State shape: ', state_shape)  # 상태 형태 출력
print('State size: ', state_size)  # 상태 크기 출력
print('Number of actions: ', number_actions)  # 행동 개수 출력

# Initializing the hyperparameters
# 하이퍼파라미터 초기화

learning_rate = 5e-4  # 학습률: 0.0005 (가중치 업데이트 크기 조절)
# 낮은 학습률을 사용하는 이유: CNN은 많은 파라미터를 가지므로 안정적인 학습 필요
minibatch_size = 64  # 미니배치 크기: 한 번에 학습할 경험의 수
# 64를 사용하는 이유: GPU 메모리와 학습 안정성의 균형
discount_factor = 0.99  # 할인 계수: 미래 보상의 중요도 (0.99는 미래를 매우 중요시)
# 0.99를 사용하는 이유: 팩맨은 장기적 전략(유령 피하기, 파워펠릿 먹기)이 중요

# Preprocessing the frames
# 프레임 전처리

from PIL import Image  # 이미지 처리를 위한 PIL 라이브러리
from torchvision import transforms  # 이미지 변환을 위한 torchvision

def preprocess_frame(frame):  # 게임 프레임을 신경망 입력에 맞게 전처리하는 함수
    frame = Image.fromarray(frame)  # numpy 배열을 PIL 이미지로 변환
    # 전처리 파이프라인 구성:
    # 1. Resize: 원본 이미지를 128x128로 크기 조정
    #    - 원본 Atari 화면(210x160)을 정사각형으로 만들어 CNN 처리 효율화
    #    - 128x128은 충분한 디테일 보존과 계산 효율성의 균형
    # 2. ToTensor: PIL 이미지를 PyTorch 텐서로 변환하고 픽셀값을 0-1로 정규화
    #    - 정규화를 하는 이유: 신경망의 안정적인 학습 (큰 픽셀값으로 인한 gradient 폭발 방지)
    preprocess = transforms.Compose([transforms.Resize((128, 128)), transforms.ToTensor()])
    # unsqueeze(0): 배치 차원 추가 (3, 128, 128) -> (1, 3, 128, 128)
    # 배치 차원을 추가하는 이유:
    # 1. PyTorch의 모든 신경망은 배치 처리를 기본으로 설계됨 (첫 번째 차원 = 배치 크기)
    # 2. 단일 이미지도 배치 크기 1로 처리해야 신경망이 정상 작동
    # 3. Conv2d는 4D 텐서를 기대: (배치크기, 채널수, 높이, 너비)
    # 4. 배치 처리를 통해 GPU 병렬 연산 최적화 가능
    return preprocess(frame).unsqueeze(0)

# Implementing the DCQN class
# DCQN (Deep Convolutional Q-Network) 클래스 구현

class Agent():  # 강화학습 에이전트 클래스
    
    def __init__(self, action_size):  # 생성자
        # GPU가 사용 가능하면 CUDA 사용, 아니면 CPU 사용
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.action_size = action_size  # 가능한 행동의 수 저장
        
        # 로컬 Q-네트워크: 학습에 사용되는 주 네트워크
        self.local_qnetwork = Network(action_size).to(self.device)
        # 타겟 Q-네트워크: 안정적인 학습을 위한 고정된 타겟 값 제공
        self.target_qnetwork = Network(action_size).to(self.device)
        
        # 타겟 네트워크를 로컬 네트워크와 동일하게 초기화 (가중치 복사)
        # 주의: 이 코드에서는 타겟 네트워크 업데이트가 구현되지 않았음
        # 실제로는 주기적으로 self.target_qnetwork.load_state_dict(self.local_qnetwork.state_dict())를 호출해야 함
        
        # Adam 옵티마이저: 로컬 네트워크의 가중치를 업데이트
        self.optimizer = optim.Adam(self.local_qnetwork.parameters(), lr = learning_rate)
        
        # 리플레이 버퍼: 최대 10,000개의 경험을 저장하는 큐
        # Experience Replay를 사용하는 이유:
        # 1. 시간적 상관관계 제거: 연속된 경험의 상관성을 깨뜨려 학습 안정화
        # 2. 데이터 효율성: 같은 경험을 여러 번 재사용하여 샘플 효율성 증가
        # 3. 재앙적 망각 방지: 이전 경험을 계속 학습하여 기억 유지
        self.memory = deque(maxlen = 10000)
    
    def step(self, state, action, reward, next_state, done):  # 환경과의 상호작용 후 학습
        # 현재 상태와 다음 상태를 전처리
        state = preprocess_frame(state)
        next_state = preprocess_frame(next_state)
        
        # 경험을 리플레이 버퍼에 저장
        self.memory.append((state, action, reward, next_state, done))
        
        # 버퍼에 충분한 경험이 쌓이면 학습 시작
        if len(self.memory) > minibatch_size:
            # 랜덤하게 미니배치 샘플링 (경험 재현을 통한 안정적 학습)
            experiences = random.sample(self.memory, k = minibatch_size)
            self.learn(experiences, discount_factor)
    
    def act(self, state, epsilon = 0.):  # 주어진 상태에서 행동 선택
        # 상태를 전처리하고 디바이스로 이동
        state = preprocess_frame(state).to(self.device)
        
        # 평가 모드로 전환 (드롭아웃, 배치정규화 비활성화)
        # eval() 모드로 전환하는 이유:
        # 1. 배치정규화(BatchNorm): 학습 시에는 현재 배치의 평균/분산 사용, 평가 시에는 학습된 전체 평균/분산 사용
        # 2. 드롭아웃(Dropout): 학습 시에는 뉴런을 랜덤하게 비활성화, 평가 시에는 모든 뉴런 사용
        # 3. 일관된 출력: 같은 입력에 대해 항상 같은 결과를 보장
        self.local_qnetwork.eval()
        
        # 그래디언트 계산 비활성화 (추론만 수행)
        # with torch.no_grad()를 사용하는 이유:
        # 1. 메모리 절약: 역전파를 위한 중간 값들을 저장하지 않음
        # 2. 계산 속도 향상: 그래디언트 계산 과정을 생략
        # 3. 실수 방지: 평가 중 실수로 가중치가 업데이트되는 것을 방지
        with torch.no_grad():
            action_values = self.local_qnetwork(state)  # Q값들 계산
        
        # 학습 모드로 다시 전환
        # train() 모드로 전환하는 이유:
        # 1. 다음 학습 단계를 위해 배치정규화와 드롭아웃을 다시 활성화
        # 2. learn() 함수에서 정상적인 학습이 가능하도록 준비
        # 3. 평가 모드와 학습 모드의 명확한 구분으로 버그 방지
        self.local_qnetwork.train()
        
        # Epsilon-greedy 정책
        if random.random() > epsilon:  # 탐욕적 선택 (exploitation)
            # 가장 높은 Q값을 가진 행동 선택
            return np.argmax(action_values.cpu().data.numpy())
        else:  # 무작위 탐험 (exploration)
            return random.choice(np.arange(self.action_size))
    
    def learn(self, experiences, discount_factor):  # 경험으로부터 학습
        # 경험 튜플을 개별 배치로 분리
        states, actions, rewards, next_states, dones = zip(*experiences)
        
        # numpy 배열을 PyTorch 텐서로 변환하고 디바이스로 이동
        states = torch.from_numpy(np.vstack(states)).float().to(self.device)
        actions = torch.from_numpy(np.vstack(actions)).long().to(self.device)
        rewards = torch.from_numpy(np.vstack(rewards)).float().to(self.device)
        next_states = torch.from_numpy(np.vstack(next_states)).float().to(self.device)
        dones = torch.from_numpy(np.vstack(dones).astype(np.uint8)).float().to(self.device)
        
        # 타겟 Q값 계산: Q*(s', a') = 타겟 네트워크의 최대 Q값
        # 타겟 네트워크를 사용하는 이유 (DQN의 핵심 혁신):
        # - 같은 네트워크로 현재 Q값과 타겟 Q값을 계산하면 불안정 (moving target 문제)
        # - 별도의 고정된 타겟 네트워크로 안정적인 학습 목표 제공
        # detach(): 그래디언트 계산에서 분리 (타겟 네트워크는 학습하지 않음)
        # max(1)[0]: 각 상태에서 최대 Q값 선택 (1은 action 차원)
        # unsqueeze(1): 차원 맞추기 (배치 처리를 위해)
        next_q_targets = self.target_qnetwork(next_states).detach().max(1)[0].unsqueeze(1)
        
        # 벨만 방정식을 사용한 타겟 계산
        # Q_target = R + γ * max(Q(s', a')) * (1 - done)
        # done이 True면 에피소드가 끝났으므로 미래 보상은 0
        q_targets = rewards + discount_factor * next_q_targets * (1 - dones)
        
        # 현재 Q값 계산: 실제 선택한 행동에 대한 Q값만 추출
        # gather(1, actions): actions 인덱스에 해당하는 Q값 선택
        q_expected = self.local_qnetwork(states).gather(1, actions)
        
        # 손실 계산: 평균 제곱 오차 (MSE)
        # MSE를 사용하는 이유: Q-learning은 회귀 문제 (Q값 예측)
        # Huber loss 대신 MSE 사용: 구현이 간단하고 대부분의 경우 충분히 효과적
        loss = F.mse_loss(q_expected, q_targets)
        
        # 역전파 및 최적화
        self.optimizer.zero_grad()  # 이전 그래디언트 초기화
        loss.backward()  # 역전파로 그래디언트 계산
        self.optimizer.step()  # 가중치 업데이트

# Initializing the DCQN agent
# DCQN 에이전트 초기화

agent = Agent(number_actions)  # 행동 개수를 입력으로 에이전트 생성

# Training the DCQN agent
# DCQN 에이전트 학습

number_episodes = 2000  # 총 학습할 에피소드 수
maximum_number_timesteps_per_episode = 10000  # 에피소드당 최대 타임스텝
epsilon_starting_value  = 1.0  # 초기 엡실론 값 (100% 탐험)
# 1.0으로 시작하는 이유: 초기에는 랜덤 탐험으로 다양한 상태 경험
epsilon_ending_value  = 0.01  # 최종 엡실론 값 (1% 탐험)
# 0.01로 유지하는 이유: 학습 후에도 약간의 탐험으로 새로운 전략 발견 가능
epsilon_decay_value  = 0.995  # 엡실론 감소율 (매 에피소드마다 곱해짐)
# 0.995를 사용하는 이유: 약 1000 에피소드에 걸쳐 서서히 탐험 감소
epsilon = epsilon_starting_value  # 현재 엡실론 값
scores_on_100_episodes = deque(maxlen = 100)  # 최근 100개 에피소드의 점수 저장

# 에피소드 반복 학습
for episode in range(1, number_episodes + 1):
    state, _ = env.reset()  # 환경 초기화 및 초기 상태 받기
    score = 0  # 현재 에피소드의 점수
    
    # 에피소드 내 타임스텝 반복
    for t in range(maximum_number_timesteps_per_episode):
        action = agent.act(state, epsilon)  # 현재 상태에서 행동 선택
        next_state, reward, done, _, _ = env.step(action)  # 행동 수행 및 결과 받기
        agent.step(state, action, reward, next_state, done)  # 경험 저장 및 학습
        state = next_state  # 상태 업데이트
        score += reward  # 점수 누적
        if done:  # 에피소드 종료 조건
            break
    
    scores_on_100_episodes.append(score)  # 점수 기록
    # 엡실론 감소 (최소값 이하로는 감소하지 않음)
    epsilon = max(epsilon_ending_value, epsilon_decay_value * epsilon)
    
    # 진행 상황 출력 (같은 줄에 덮어쓰기)
    print('\rEpisode {}\tAverage Score: {:.2f}'.format(episode, np.mean(scores_on_100_episodes)), end = "")
    
    # 100 에피소드마다 줄바꿈하여 출력
    if episode % 100 == 0:
        print('\rEpisode {}\tAverage Score: {:.2f}'.format(episode, np.mean(scores_on_100_episodes)))
    
    # 목표 점수 달성 시 학습 종료
    if np.mean(scores_on_100_episodes) >= 500.0:
        print('\nEnvironment solved in {:d} episodes!\tAverage Score: {:.2f}'.format(episode - 100, np.mean(scores_on_100_episodes)))
        # 학습된 모델 저장
        torch.save(agent.local_qnetwork.state_dict(), 'checkpoint.pth')
        break

# Part 3 - Visualizing the results
# 파트 3 - 결과 시각화

import glob  # 파일 패턴 매칭을 위한 모듈
import io  # 입출력 스트림 처리
import base64  # base64 인코딩/디코딩
import imageio  # 이미지/비디오 입출력
from IPython.display import HTML, display  # Jupyter 노트북에서 HTML 표시
from gym.wrappers.monitoring.video_recorder import VideoRecorder  # 비디오 녹화

def show_video_of_model(agent, env_name):  # 학습된 모델의 플레이 영상 생성
    # 렌더링 모드를 'rgb_array'로 설정하여 환경 생성
    import ale_py
    gym.register_envs(ale_py)  # 새 함수 호출에서도 ALE 등록 필요
    env = gym.make(env_name, render_mode='rgb_array')
    state, _ = env.reset()  # 환경 초기화
    done = False  # 에피소드 종료 플래그
    frames = []  # 프레임 저장 리스트
    
    # 에피소드가 끝날 때까지 반복
    while not done:
        frame = env.render()  # 현재 프레임 렌더링
        frames.append(frame)  # 프레임 저장
        action = agent.act(state)  # 학습된 정책으로 행동 선택 (epsilon=0)
        state, reward, done, _, _ = env.step(action)  # 행동 수행
    
    env.close()  # 환경 종료
    # 프레임들을 비디오 파일로 저장 (30 FPS)
    imageio.mimsave('video.mp4', frames, fps=30)

# 모델의 플레이 영상 생성
show_video_of_model(agent, 'ALE/MsPacman-v5')

def show_video():  # 저장된 비디오를 Jupyter 노트북에 표시
    mp4list = glob.glob('*.mp4')  # 현재 디렉토리의 모든 mp4 파일 찾기
    if len(mp4list) > 0:  # mp4 파일이 있으면
        mp4 = mp4list[0]  # 첫 번째 파일 선택
        video = io.open(mp4, 'r+b').read()  # 바이너리 모드로 비디오 읽기
        encoded = base64.b64encode(video)  # base64로 인코딩
        # HTML video 태그로 비디오 표시
        display(HTML(data='''<video alt="test" autoplay 
                loop controls style="height: 400px;">
                <source src="data:video/mp4;base64,{0}" type="video/mp4" />
             </video>'''.format(encoded.decode('ascii'))))
    else:
        print("Could not find video")  # 비디오 파일이 없으면 메시지 출력

# 비디오 표시
show_video()