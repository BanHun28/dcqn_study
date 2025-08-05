# Deep Convolutional Q-Learning (DCQN) 완벽 이해 가이드

## 📚 목차
1. [DCQN vs DQN - 핵심 차이점](#1-dcqn-vs-dqn---핵심-차이점)
2. [환경 설정](#2-환경-설정)
3. [신경망 아키텍처](#3-신경망-아키텍처)
4. [DCQN 에이전트 구현](#4-dcqn-에이전트-구현)
5. [학습 프로세스](#5-학습-프로세스)
6. [핵심 개념 상세 설명](#6-핵심-개념-상세-설명)
7. [실행 및 결과 시각화](#7-실행-및-결과-시각화)

---

## 1. DCQN vs DQN - 핵심 차이점

### DQN (Deep Q-Network)
- **구조**: 입력층 → 완전 연결 레이어(FC) → 출력층
- **입력**: 1차원 벡터 (상태를 평탄화)
- **단점**: 이미지의 공간적 정보 손실

### DCQN (Deep Convolutional Q-Network)
- **구조**: 입력층 → **컨볼루션 레이어(Conv)** → FC 레이어 → 출력층
- **입력**: 2D/3D 이미지 (게임 화면)
- **장점**: 공간적 특징(패턴, 엣지, 객체) 효과적 추출

```python
# DQN 예시 (평탄화된 입력)
input_vector = state.flatten()  # [210*160*3] = 100,800차원 벡터

# DCQN 예시 (이미지 입력 보존)
input_image = state  # [3, 128, 128] 3채널 이미지
```

---

## 2. 환경 설정

### 필요한 라이브러리
```python
import torch          # PyTorch 딥러닝 프레임워크
import torch.nn as nn # 신경망 모듈
import gymnasium as gym # 강화학습 환경
import ale_py        # Atari 게임 환경
from collections import deque # 리플레이 버퍼
```

### MsPacman 환경 초기화
```python
# ALE 환경 등록 (필수!)
gym.register_envs(ale_py)

# 환경 생성
env = gym.make('ALE/MsPacman-v5', render_mode=None)
state_shape = (210, 160, 3)  # 높이 x 너비 x RGB채널
number_actions = 9            # 가능한 행동 수
```

---

## 3. 신경망 아키텍처

### DCQN 네트워크 구조

```python
class Network(nn.Module):
    def __init__(self, action_size, seed=42):
        super(Network, self).__init__()
        
        # 컨볼루션 레이어 스택
        # Conv1: 3채널 RGB → 32개 특징맵
        self.conv1 = nn.Conv2d(3, 32, kernel_size=8, stride=4)
        self.bn1 = nn.BatchNorm2d(32)  # 배치 정규화
        
        # Conv2: 32 → 64 특징맵
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.bn2 = nn.BatchNorm2d(64)
        
        # Conv3: 64 → 64 특징맵 (세밀한 특징 추출)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
        self.bn3 = nn.BatchNorm2d(64)
        
        # Conv4: 64 → 128 특징맵
        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, stride=1)
        self.bn4 = nn.BatchNorm2d(128)
        
        # 완전 연결 레이어
        self.fc1 = nn.Linear(10 * 10 * 128, 512)  # 평탄화 후 처리
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, action_size)    # Q값 출력
```

### 레이어별 역할 설명

| 레이어 | 커널 크기 | 스트라이드 | 역할 |
|--------|-----------|------------|------|
| Conv1 | 8×8 | 4 | 큰 패턴 감지 (팩맨, 유령 전체) |
| Conv2 | 4×4 | 2 | 중간 크기 특징 추출 |
| Conv3 | 3×3 | 1 | 세부 패턴 감지 (점, 파워펠릿) |
| Conv4 | 3×3 | 1 | 복잡한 특징 조합 |

### 순전파 과정
```python
def forward(self, state):
    # 컨볼루션 + 배치정규화 + ReLU 활성화
    x = F.relu(self.bn1(self.conv1(state)))  # [B, 32, H/4, W/4]
    x = F.relu(self.bn2(self.conv2(x)))      # [B, 64, H/8, W/8]
    x = F.relu(self.bn3(self.conv3(x)))      # [B, 64, H/8-2, W/8-2]
    x = F.relu(self.bn4(self.conv4(x)))      # [B, 128, H/8-4, W/8-4]
    
    # 평탄화: 3D 텐서 → 1D 벡터
    x = x.view(x.size(0), -1)  # [B, 128*10*10]
    
    # FC 레이어로 Q값 계산
    x = F.relu(self.fc1(x))     # [B, 512]
    x = F.relu(self.fc2(x))     # [B, 256]
    return self.fc3(x)          # [B, action_size] Q값들
```

---

## 4. DCQN 에이전트 구현

### 핵심 구성 요소

```python
class Agent():
    def __init__(self, action_size):
        # 디바이스 설정
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        
        # 두 개의 네트워크 (Double DQN)
        self.local_qnetwork = Network(action_size).to(self.device)   # 학습용
        self.target_qnetwork = Network(action_size).to(self.device)  # 타겟 계산용
        
        # 옵티마이저
        self.optimizer = optim.Adam(self.local_qnetwork.parameters(), lr=5e-4)
        
        # 리플레이 버퍼 (Experience Replay)
        self.memory = deque(maxlen=10000)
```

### 주요 메서드

#### 1. `act()` - 행동 선택
```python
def act(self, state, epsilon=0.):
    state = preprocess_frame(state).to(self.device)
    
    # 평가 모드 (배치정규화를 추론 모드로)
    self.local_qnetwork.eval()
    
    with torch.no_grad():  # 그래디언트 계산 비활성화
        action_values = self.local_qnetwork(state)
    
    self.local_qnetwork.train()  # 다시 학습 모드로
    
    # Epsilon-greedy 정책
    if random.random() > epsilon:
        return np.argmax(action_values.cpu().data.numpy())  # 탐욕적 선택
    else:
        return random.choice(np.arange(self.action_size))   # 무작위 탐험
```

#### 2. `step()` - 경험 저장 및 학습
```python
def step(self, state, action, reward, next_state, done):
    # 경험을 리플레이 버퍼에 저장
    state = preprocess_frame(state)
    next_state = preprocess_frame(next_state)
    self.memory.append((state, action, reward, next_state, done))
    
    # 충분한 경험이 쌓이면 학습
    if len(self.memory) > minibatch_size:
        experiences = random.sample(self.memory, k=minibatch_size)
        self.learn(experiences, discount_factor)
```

#### 3. `learn()` - 신경망 학습
```python
def learn(self, experiences, discount_factor):
    states, actions, rewards, next_states, dones = zip(*experiences)
    
    # 텐서 변환
    states = torch.from_numpy(np.vstack(states)).float().to(self.device)
    actions = torch.from_numpy(np.vstack(actions)).long().to(self.device)
    rewards = torch.from_numpy(np.vstack(rewards)).float().to(self.device)
    next_states = torch.from_numpy(np.vstack(next_states)).float().to(self.device)
    dones = torch.from_numpy(np.vstack(dones).astype(np.uint8)).float().to(self.device)
    
    # 타겟 Q값 계산 (벨만 방정식)
    next_q_targets = self.target_qnetwork(next_states).detach().max(1)[0].unsqueeze(1)
    q_targets = rewards + discount_factor * next_q_targets * (1 - dones)
    
    # 현재 Q값
    q_expected = self.local_qnetwork(states).gather(1, actions)
    
    # 손실 계산 및 역전파
    loss = F.mse_loss(q_expected, q_targets)
    self.optimizer.zero_grad()
    loss.backward()
    self.optimizer.step()
```

---

## 5. 학습 프로세스

### 하이퍼파라미터 설정
```python
learning_rate = 5e-4              # 학습률
minibatch_size = 64              # 미니배치 크기
discount_factor = 0.99           # 할인 계수 (γ)
number_episodes = 2000           # 총 에피소드 수
epsilon_starting_value = 1.0    # 초기 탐험율 (100%)
epsilon_ending_value = 0.01     # 최종 탐험율 (1%)
epsilon_decay_value = 0.995     # 탐험율 감소율
```

### 학습 루프
```python
for episode in range(1, number_episodes + 1):
    state, _ = env.reset()
    score = 0
    
    for t in range(maximum_number_timesteps_per_episode):
        # 1. 행동 선택 (ε-greedy)
        action = agent.act(state, epsilon)
        
        # 2. 환경과 상호작용
        next_state, reward, done, _, _ = env.step(action)
        
        # 3. 경험 저장 및 학습
        agent.step(state, action, reward, next_state, done)
        
        # 4. 상태 업데이트
        state = next_state
        score += reward
        
        if done:
            break
    
    # 엡실론 감소
    epsilon = max(epsilon_ending_value, epsilon_decay_value * epsilon)
```

---

## 6. 핵심 개념 상세 설명

### 🎯 Experience Replay
리플레이 버퍼에 경험을 저장하고 랜덤 샘플링하는 이유:
1. **시간적 상관관계 제거**: 연속된 경험의 상관성 깨뜨리기
2. **데이터 효율성**: 같은 경험 여러 번 재사용
3. **재앙적 망각 방지**: 과거 경험 지속 학습

### 🎯 타겟 네트워크
두 개의 네트워크를 사용하는 이유:
- **문제**: 같은 네트워크로 현재 Q값과 타겟 Q값 계산 시 불안정
- **해결**: 별도의 고정된 타겟 네트워크로 안정적인 학습 목표 제공

### 🎯 배치 정규화 (BatchNorm)
```python
self.bn1 = nn.BatchNorm2d(32)
```
- **학습 시**: 현재 미니배치의 평균/분산으로 정규화
- **평가 시**: 전체 데이터의 평균/분산으로 정규화
- **효과**: Gradient vanishing/exploding 문제 완화

### 🎯 벨만 방정식
```python
Q_target = R + γ * max(Q(s', a'))
```
- `R`: 즉각적 보상
- `γ`: 할인 계수 (미래 보상의 중요도)
- `max(Q(s', a'))`: 다음 상태의 최대 Q값

### 🎯 Epsilon-Greedy 정책
```python
if random.random() > epsilon:
    action = argmax(Q_values)  # 탐욕적 (Exploitation)
else:
    action = random_action()    # 탐험 (Exploration)
```
- 초기: 100% 탐험으로 다양한 경험 수집
- 후기: 1% 탐험 유지로 새로운 전략 발견

---

## 7. 실행 및 결과 시각화

### 프레임 전처리
```python
def preprocess_frame(frame):
    frame = Image.fromarray(frame)
    # 1. 크기 조정: 210x160 → 128x128
    # 2. 정규화: 0-255 → 0-1
    preprocess = transforms.Compose([
        transforms.Resize((128, 128)), 
        transforms.ToTensor()
    ])
    return preprocess(frame).unsqueeze(0)  # 배치 차원 추가
```

### 성공 기준
```python
if np.mean(scores_on_100_episodes) >= 500.0:
    print('Environment solved!')
    torch.save(agent.local_qnetwork.state_dict(), 'checkpoint.pth')
```

### 학습된 모델로 플레이
```python
def show_video_of_model(agent, env_name):
    env = gym.make(env_name, render_mode='rgb_array')
    state, _ = env.reset()
    frames = []
    
    while not done:
        frame = env.render()
        frames.append(frame)
        action = agent.act(state)  # epsilon=0 (순수 학습된 정책)
        state, reward, done, _, _ = env.step(action)
    
    imageio.mimsave('video.mp4', frames, fps=30)
```

---

## 🎮 실전 팁

### 학습 개선 방법
1. **타겟 네트워크 업데이트**: 주기적으로 타겟 네트워크 가중치 업데이트
2. **Gradient Clipping**: 그래디언트 폭발 방지
3. **Prioritized Experience Replay**: 중요한 경험 우선 학습
4. **Double DQN**: 과대평가 문제 해결
5. **Dueling DQN**: 가치와 이점 함수 분리

### 디버깅 체크리스트
- [ ] 환경이 제대로 리셋되는가?
- [ ] 전처리가 올바르게 적용되는가?
- [ ] 리플레이 버퍼가 채워지는가?
- [ ] 손실이 감소하는가?
- [ ] 엡실론이 적절히 감소하는가?

---

## 📊 예상 결과

| 에피소드 | 평균 점수 | 엡실론 |
|---------|----------|--------|
| 100 | ~200 | 0.60 |
| 500 | ~350 | 0.08 |
| 1000 | ~450 | 0.01 |
| 1500+ | 500+ | 0.01 |

---

## 🚀 다음 단계

1. **Rainbow DQN**: 모든 개선 기법 통합
2. **A3C/A2C**: 비동기 학습
3. **PPO**: 정책 경사 방법
4. **다른 게임**: Breakout, Space Invaders 등

---

## 📚 참고 자료

- [DQN 원논문 (2015)](https://www.nature.com/articles/nature14236)
- [Double DQN (2016)](https://arxiv.org/abs/1509.06461)
- [Dueling DQN (2016)](https://arxiv.org/abs/1511.06581)
- [Rainbow DQN (2018)](https://arxiv.org/abs/1710.02298)

---

**이 가이드를 통해 DCQN의 모든 구성 요소와 작동 원리를 완벽히 이해할 수 있습니다!**