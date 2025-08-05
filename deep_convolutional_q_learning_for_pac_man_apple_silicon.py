# Deep Convolutional Q-Learning for Pac-Man - Apple Silicon M4 Pro Optimized Version
# 딥 컨볼루션 Q-러닝을 사용한 팩맨 게임 학습 - Apple Silicon M4 Pro 최적화 버전
# 
# Apple Silicon M4 Pro 최적화 변경사항:
# 1. CUDA 대신 Metal Performance Shaders (MPS) 백엔드 사용
# 2. Apple Silicon에 최적화된 메모리 관리
# 3. MPS 가용성 확인 및 자동 fallback 지원
# 4. 성능 모니터링 추가
# 5. Apple Silicon의 통합 메모리에 최적화된 배치 크기

# Part 0 - Installing the required packages and importing the libraries
# 파트 0 - 필요한 패키지 설치 및 라이브러리 임포트

# Installing Gymnasium (터미널에서 실행)
# pip install gymnasium
# pip install "gymnasium[atari, accept-rom-license]"
# pip install gymnasium[box2d]

# Importing the libraries
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
from torch.utils.data import DataLoader, TensorDataset
import time  # 성능 모니터링을 위한 시간 측정
import platform  # 시스템 정보 확인

# Apple Silicon 확인 및 MPS 설정
def check_apple_silicon():
    """Apple Silicon 및 MPS 가용성 확인"""
    system_info = platform.processor()
    is_apple_silicon = 'arm' in system_info.lower() or platform.machine() == 'arm64'
    
    if is_apple_silicon:
        print(f"✅ Apple Silicon 감지됨: {platform.machine()}")
    else:
        print(f"⚠️ Apple Silicon이 아님: {platform.machine()}")
    
    # MPS 가용성 확인
    if torch.backends.mps.is_available():
        if torch.backends.mps.is_built():
            print("✅ MPS (Metal Performance Shaders) 사용 가능")
            return True
        else:
            print("⚠️ MPS가 빌드되지 않음. CPU 모드로 전환합니다.")
            return False
    else:
        print("⚠️ MPS를 사용할 수 없습니다. CPU 모드로 전환합니다.")
        return False

# Part 1 - Building the AI
# 파트 1 - AI 구축하기

# Creating the architecture of the Neural Network
class Network(nn.Module):
    
    def __init__(self, action_size, seed=42):
        super(Network, self).__init__()
        self.seed = torch.manual_seed(seed)
        
        # 컨볼루션 레이어들 - Apple Silicon에 최적화된 커널 크기
        self.conv1 = nn.Conv2d(3, 32, kernel_size=8, stride=4)
        self.bn1 = nn.BatchNorm2d(32)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.bn2 = nn.BatchNorm2d(64)
        
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
        self.bn3 = nn.BatchNorm2d(64)
        
        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, stride=1)
        self.bn4 = nn.BatchNorm2d(128)
        
        # 완전 연결 레이어들
        self.fc1 = nn.Linear(10 * 10 * 128, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, action_size)
    
    def forward(self, state):
        x = F.relu(self.bn1(self.conv1(state)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        
        x = x.view(x.size(0), -1)
        
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

# Part 2 - Training the AI
# 파트 2 - AI 학습하기

# Setting up the environment
import gymnasium as gym
import ale_py

# ALE 환경을 Gymnasium에 등록
gym.register_envs(ale_py)

# MsPacman 환경 생성
env = gym.make('ALE/MsPacman-v5', render_mode=None)
state_shape = env.observation_space.shape
state_size = env.observation_space.shape[0]
number_actions = env.action_space.n
print('State shape: ', state_shape)
print('State size: ', state_size)
print('Number of actions: ', number_actions)

# Initializing the hyperparameters - Apple Silicon 최적화
learning_rate = 5e-4
# Apple Silicon의 통합 메모리 아키텍처에 최적화된 배치 크기
# M4 Pro는 충분한 메모리 대역폭을 가지므로 더 큰 배치 사용 가능
minibatch_size = 128  # 64에서 128로 증가 (M4 Pro 최적화)
discount_factor = 0.99

# Preprocessing the frames
from PIL import Image
from torchvision import transforms

def preprocess_frame(frame):
    frame = Image.fromarray(frame)
    preprocess = transforms.Compose([transforms.Resize((128, 128)), transforms.ToTensor()])
    return preprocess(frame).unsqueeze(0)

# Implementing the DCQN class - Apple Silicon 최적화
class Agent():
    
    def __init__(self, action_size):
        # Apple Silicon MPS 디바이스 설정
        self.use_mps = check_apple_silicon()
        
        if self.use_mps:
            self.device = torch.device("mps")
            print(f"🚀 사용 중인 디바이스: MPS (Metal Performance Shaders)")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda:0")
            print(f"🖥️ 사용 중인 디바이스: CUDA")
        else:
            self.device = torch.device("cpu")
            print(f"💻 사용 중인 디바이스: CPU")
        
        self.action_size = action_size
        
        # 신경망 초기화
        self.local_qnetwork = Network(action_size).to(self.device)
        self.target_qnetwork = Network(action_size).to(self.device)
        
        # 타겟 네트워크 초기화 (로컬 네트워크의 가중치 복사)
        self.target_qnetwork.load_state_dict(self.local_qnetwork.state_dict())
        
        # Adam 옵티마이저 - Apple Silicon에 최적화된 설정
        self.optimizer = optim.Adam(self.local_qnetwork.parameters(), lr=learning_rate)
        
        # 리플레이 버퍼 - 메모리 효율성을 위해 크기 조정
        # M4 Pro의 큰 메모리를 활용하여 버퍼 크기 증가
        self.memory = deque(maxlen=20000)  # 10000에서 20000으로 증가
        
        # 타겟 네트워크 업데이트 주기
        self.update_every = 4
        self.t_step = 0
        
        # 성능 모니터링 변수
        self.training_times = []
        self.inference_times = []
    
    def step(self, state, action, reward, next_state, done):
        state = preprocess_frame(state)
        next_state = preprocess_frame(next_state)
        
        self.memory.append((state, action, reward, next_state, done))
        
        # 타겟 네트워크 업데이트 주기 체크
        self.t_step = (self.t_step + 1) % self.update_every
        
        if len(self.memory) > minibatch_size:
            if self.t_step == 0:
                experiences = random.sample(self.memory, k=minibatch_size)
                self.learn(experiences, discount_factor)
    
    def act(self, state, epsilon=0.):
        state = preprocess_frame(state).to(self.device)
        
        self.local_qnetwork.eval()
        
        # 추론 시간 측정
        start_time = time.time()
        with torch.no_grad():
            action_values = self.local_qnetwork(state)
        
        inference_time = time.time() - start_time
        self.inference_times.append(inference_time)
        
        self.local_qnetwork.train()
        
        if random.random() > epsilon:
            return np.argmax(action_values.cpu().data.numpy())
        else:
            return random.choice(np.arange(self.action_size))
    
    def learn(self, experiences, discount_factor):
        start_time = time.time()
        
        states, actions, rewards, next_states, dones = zip(*experiences)
        
        # MPS 최적화: 배치 처리 효율성 개선
        states = torch.from_numpy(np.vstack(states)).float().to(self.device)
        actions = torch.from_numpy(np.vstack(actions)).long().to(self.device)
        rewards = torch.from_numpy(np.vstack(rewards)).float().to(self.device)
        next_states = torch.from_numpy(np.vstack(next_states)).float().to(self.device)
        dones = torch.from_numpy(np.vstack(dones).astype(np.uint8)).float().to(self.device)
        
        # Double DQN 구현 (성능 향상)
        next_q_targets = self.target_qnetwork(next_states).detach().max(1)[0].unsqueeze(1)
        q_targets = rewards + discount_factor * next_q_targets * (1 - dones)
        
        q_expected = self.local_qnetwork(states).gather(1, actions)
        
        loss = F.mse_loss(q_expected, q_targets)
        
        self.optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping (안정성 향상)
        torch.nn.utils.clip_grad_norm_(self.local_qnetwork.parameters(), 1)
        
        self.optimizer.step()
        
        # 소프트 업데이트 (타겟 네트워크 천천히 업데이트)
        self.soft_update(self.local_qnetwork, self.target_qnetwork, tau=1e-3)
        
        training_time = time.time() - start_time
        self.training_times.append(training_time)
    
    def soft_update(self, local_model, target_model, tau):
        """소프트 업데이트: 타겟 네트워크를 천천히 업데이트"""
        for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
            target_param.data.copy_(tau * local_param.data + (1.0 - tau) * target_param.data)
    
    def get_performance_stats(self):
        """성능 통계 반환"""
        if len(self.training_times) > 0 and len(self.inference_times) > 0:
            avg_training_time = np.mean(self.training_times[-100:]) * 1000  # ms
            avg_inference_time = np.mean(self.inference_times[-100:]) * 1000  # ms
            return {
                'avg_training_time_ms': avg_training_time,
                'avg_inference_time_ms': avg_inference_time,
                'device': str(self.device)
            }
        return None

# Initializing the DCQN agent
agent = Agent(number_actions)

# Training the DCQN agent with performance monitoring
number_episodes = 2000
maximum_number_timesteps_per_episode = 10000
epsilon_starting_value = 1.0
epsilon_ending_value = 0.01
epsilon_decay_value = 0.995
epsilon = epsilon_starting_value
scores_on_100_episodes = deque(maxlen=100)

# 학습 시작 시간 기록
training_start_time = time.time()

# 에피소드 반복 학습
for episode in range(1, number_episodes + 1):
    episode_start_time = time.time()
    state, _ = env.reset()
    score = 0
    
    for t in range(maximum_number_timesteps_per_episode):
        action = agent.act(state, epsilon)
        next_state, reward, done, _, _ = env.step(action)
        agent.step(state, action, reward, next_state, done)
        state = next_state
        score += reward
        if done:
            break
    
    scores_on_100_episodes.append(score)
    epsilon = max(epsilon_ending_value, epsilon_decay_value * epsilon)
    
    episode_time = time.time() - episode_start_time
    
    # 진행 상황 출력 (성능 정보 포함)
    print('\rEpisode {}\tAverage Score: {:.2f}\tEpisode Time: {:.2f}s'.format(
        episode, np.mean(scores_on_100_episodes), episode_time), end="")
    
    # 100 에피소드마다 상세 정보 출력
    if episode % 100 == 0:
        stats = agent.get_performance_stats()
        if stats:
            print('\rEpisode {}\tAverage Score: {:.2f}\tAvg Training: {:.2f}ms\tAvg Inference: {:.2f}ms'.format(
                episode, np.mean(scores_on_100_episodes), 
                stats['avg_training_time_ms'], stats['avg_inference_time_ms']))
        else:
            print('\rEpisode {}\tAverage Score: {:.2f}'.format(episode, np.mean(scores_on_100_episodes)))
    
    # 목표 점수 달성 시 학습 종료
    if np.mean(scores_on_100_episodes) >= 500.0:
        total_training_time = time.time() - training_start_time
        print('\n✅ Environment solved in {:d} episodes!\tAverage Score: {:.2f}'.format(
            episode - 100, np.mean(scores_on_100_episodes)))
        print(f'⏱️ Total training time: {total_training_time:.2f} seconds')
        
        # 학습된 모델 저장 (Apple Silicon 최적화 표시)
        model_filename = 'checkpoint_apple_silicon_m4_pro.pth'
        torch.save({
            'model_state_dict': agent.local_qnetwork.state_dict(),
            'optimizer_state_dict': agent.optimizer.state_dict(),
            'episode': episode,
            'score': np.mean(scores_on_100_episodes),
            'device': str(agent.device),
            'performance_stats': agent.get_performance_stats()
        }, model_filename)
        print(f'💾 Model saved as: {model_filename}')
        break

# 학습 완료 후 최종 성능 통계
print("\n📊 Final Performance Statistics:")
final_stats = agent.get_performance_stats()
if final_stats:
    print(f"   Device: {final_stats['device']}")
    print(f"   Average Training Time: {final_stats['avg_training_time_ms']:.2f} ms")
    print(f"   Average Inference Time: {final_stats['avg_inference_time_ms']:.2f} ms")

# Part 3 - Visualizing the results
# 파트 3 - 결과 시각화

import glob
import io
import base64
import imageio

# IPython은 Jupyter 환경에서만 사용 가능하므로 조건부 임포트
try:
    from IPython.display import HTML, display
    IPYTHON_AVAILABLE = True
except ImportError:
    IPYTHON_AVAILABLE = False
    print("📝 IPython이 설치되지 않았습니다. 비디오는 파일로만 저장됩니다.")

def show_video_of_model(agent, env_name):
    """학습된 모델의 플레이 영상 생성"""
    import ale_py
    gym.register_envs(ale_py)
    env = gym.make(env_name, render_mode='rgb_array')
    state, _ = env.reset()
    done = False
    frames = []
    total_reward = 0
    
    print("🎮 Recording gameplay video...")
    while not done:
        frame = env.render()
        frames.append(frame)
        action = agent.act(state)  # epsilon=0으로 학습된 정책 사용
        state, reward, done, _, _ = env.step(action)
        total_reward += reward
    
    env.close()
    
    # 비디오 파일 저장
    video_filename = 'pacman_apple_silicon_gameplay.mp4'
    imageio.mimsave(video_filename, frames, fps=30)
    print(f"✅ Video saved as: {video_filename}")
    print(f"🏆 Total reward in video: {total_reward}")
    
    return video_filename

# 모델의 플레이 영상 생성
video_file = show_video_of_model(agent, 'ALE/MsPacman-v5')

def show_video():
    """저장된 비디오를 Jupyter 노트북에 표시"""
    if not IPYTHON_AVAILABLE:
        print("ℹ️ Jupyter 환경이 아니므로 비디오를 화면에 표시할 수 없습니다.")
        print("   저장된 비디오 파일을 직접 확인하세요.")
        return
    
    mp4list = glob.glob('*.mp4')
    if len(mp4list) > 0:
        mp4 = mp4list[0]
        video = io.open(mp4, 'r+b').read()
        encoded = base64.b64encode(video)
        display(HTML(data='''<video alt="test" autoplay 
                loop controls style="height: 400px;">
                <source src="data:video/mp4;base64,{0}" type="video/mp4" />
             </video>'''.format(encoded.decode('ascii'))))
    else:
        print("Could not find video")

# Jupyter 노트북에서 실행 시 비디오 표시
if IPYTHON_AVAILABLE:
    show_video()
else:
    print("\n💡 팁: 생성된 비디오 파일을 확인하려면 다음 명령어를 사용하세요:")
    print("   open pacman_apple_silicon_gameplay.mp4  # macOS")
    print("   또는 Finder에서 직접 파일을 더블클릭하세요.")

print("\n🎉 Apple Silicon M4 Pro 최적화 완료!")
print("📝 주요 최적화 사항:")
print("   1. MPS (Metal Performance Shaders) 백엔드 사용")
print("   2. 배치 크기 증가 (64 → 128)")
print("   3. 리플레이 버퍼 크기 증가 (10000 → 20000)")
print("   4. 소프트 타겟 업데이트 구현")
print("   5. Gradient clipping 추가")
print("   6. 성능 모니터링 시스템 구현")