# 팩맨 Deep Convolutional Q-Learning

이 프로젝트는 Deep Convolutional Q-Network (DCQN)을 사용하여 팩맨 게임을 학습하는 강화학습 구현입니다.

## 🎮 프로젝트 개요

- **목표**: CNN과 Q-Learning을 결합한 DCQN으로 팩맨 게임 마스터하기
- **환경**: ALE/MsPacman-v5 (Arcade Learning Environment)
- **알고리즘**: Deep Convolutional Q-Learning with Experience Replay

## 🚀 빠른 시작

### 1. 자동 설정 및 실행

```bash
# 실행 권한이 없다면 먼저 추가
chmod +x setup_and_run.sh

# 스크립트 실행
./setup_and_run.sh
```

스크립트가 자동으로:
- Python 가상환경 생성
- 필요한 패키지 설치
- 환경 테스트
- 학습 실행 옵션 제공

### 2. 수동 설정

```bash
# 가상환경 생성
python3 -m venv pacman_dcqn_env

# 가상환경 활성화
source pacman_dcqn_env/bin/activate  # macOS/Linux
# pacman_dcqn_env\Scripts\activate  # Windows

# 패키지 설치
pip install -r requirements.txt

# 코드 실행
python deep_convolutional_q_learning_for_pac_man_complete_code.py
```

## 📋 시스템 요구사항

- Python 3.8 이상
- macOS, Linux, 또는 Windows
- 최소 4GB RAM
- (선택) NVIDIA GPU (CUDA 지원)

### macOS 추가 요구사항
```bash
# Homebrew가 설치되어 있다면
brew install sdl2
```

## 🏗️ 프로젝트 구조

```
.
├── deep_convolutional_q_learning_for_pac_man_complete_code.py  # 메인 학습 코드
├── setup_and_run.sh  # 자동 설정 스크립트
├── requirements.txt  # Python 패키지 목록
└── README.md        # 이 파일
```

## 🎯 주요 기능

1. **CNN 아키텍처**: 4개의 컨볼루션 레이어로 게임 화면에서 특징 추출
2. **Experience Replay**: 과거 경험을 재사용하여 학습 안정화
3. **Target Network**: 학습 안정성을 위한 별도의 타겟 네트워크
4. **Epsilon-Greedy**: 탐험과 활용의 균형

## 🔧 하이퍼파라미터

- 학습률: 5e-4
- 배치 크기: 64
- 할인 계수: 0.99
- 에피소드 수: 2000
- 리플레이 버퍼 크기: 10,000

## 📊 학습 모니터링

학습 중 콘솔에 다음 정보가 표시됩니다:
- 현재 에피소드
- 최근 100 에피소드 평균 점수

목표: 평균 점수 500점 이상 달성

## 💾 모델 저장

학습이 완료되면 `checkpoint.pth` 파일로 모델이 저장됩니다.

## 🎥 결과 시각화

학습 완료 후 `video.mp4` 파일이 생성되어 학습된 에이전트의 플레이를 확인할 수 있습니다.

## ⚠️ 문제 해결

### "No module named 'gymnasium'" 오류
```bash
pip install gymnasium
pip install "gymnasium[atari,accept-rom-license]"
```

### 렌더링 문제 (macOS)
```bash
brew install sdl2
```

### GPU 사용 확인
```python
import torch
print(torch.cuda.is_available())
```

## 📚 참고 자료

- [Gymnasium 문서](https://gymnasium.farama.org/)
- [PyTorch 문서](https://pytorch.org/docs/stable/index.html)
- [DQN 논문](https://arxiv.org/abs/1312.5602)