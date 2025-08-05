#!/bin/bash

# 팩맨 Deep Convolutional Q-Learning 환경 설정 및 실행 스크립트 - Apple Silicon M4 Pro 최적화
# 이 스크립트는 Apple Silicon에 최적화된 가상환경을 생성하고 필요한 패키지를 설치한 후 코드를 실행합니다

# 색상 정의 (터미널 출력을 보기 쉽게)
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
MAGENTA='\033[0;35m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# 에러 발생 시 스크립트 중단
set -e

echo -e "${MAGENTA}=== 팩맨 DCQN Apple Silicon M4 Pro 최적화 환경 설정 시작 ===${NC}"
echo -e "${CYAN}🍎 Apple Silicon에 최적화된 설정을 적용합니다.${NC}"

# 0. Apple Silicon 확인
echo -e "\n${YELLOW}0. 시스템 정보 확인 중...${NC}"
if [[ $(uname -m) == "arm64" ]]; then
    echo -e "${GREEN}✅ Apple Silicon 감지됨: $(uname -m)${NC}"
    echo -e "${GREEN}   프로세서: $(sysctl -n machdep.cpu.brand_string)${NC}"
else
    echo -e "${YELLOW}⚠️ Apple Silicon이 아닙니다. 일반 설정으로 진행합니다.${NC}"
fi

# 1. Python 버전 확인
echo -e "\n${YELLOW}1. Python 버전 확인 중...${NC}"
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}Python3가 설치되어 있지 않습니다. Python 3.8 이상을 설치해주세요.${NC}"
    echo -e "${YELLOW}Apple Silicon에서는 Homebrew를 통한 설치를 권장합니다:${NC}"
    echo -e "${CYAN}brew install python@3.11${NC}"
    exit 1
fi

python_version=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
python_full_version=$(python3 --version)
echo -e "현재 Python 버전: ${GREEN}$python_full_version${NC}"

# Python 버전이 3.8 이상인지 확인
min_version="3.8"
if [ "$(printf '%s\n' "$min_version" "$python_version" | sort -V | head -n1)" != "$min_version" ]; then
    echo -e "${RED}Python 3.8 이상이 필요합니다. 현재 버전: $python_version${NC}"
    exit 1
fi

# 2. 가상환경 생성
VENV_NAME="pacman_dcqn_m4_env"
echo -e "\n${YELLOW}2. 가상환경 '$VENV_NAME' 생성 중...${NC}"

if [ -d "$VENV_NAME" ]; then
    echo -e "${YELLOW}기존 가상환경이 존재합니다. 삭제하고 새로 생성하시겠습니까? (y/n)${NC}"
    read -r response
    if [[ "$response" == "y" ]]; then
        rm -rf "$VENV_NAME"
        python3 -m venv "$VENV_NAME"
        echo -e "${GREEN}새로운 가상환경이 생성되었습니다.${NC}"
    else
        echo -e "${YELLOW}기존 가상환경을 사용합니다.${NC}"
    fi
else
    python3 -m venv "$VENV_NAME"
    echo -e "${GREEN}가상환경이 생성되었습니다.${NC}"
fi

# 3. 가상환경 활성화
echo -e "\n${YELLOW}3. 가상환경 활성화 중...${NC}"
source "$VENV_NAME/bin/activate"
echo -e "${GREEN}가상환경이 활성화되었습니다.${NC}"

# 4. pip 업그레이드
echo -e "\n${YELLOW}4. pip 업그레이드 중...${NC}"
pip install --upgrade pip setuptools wheel

# 5. Apple Silicon 최적화 PyTorch 설치
echo -e "\n${YELLOW}5. Apple Silicon 최적화 PyTorch 설치 중...${NC}"
echo -e "${CYAN}Metal Performance Shaders (MPS) 지원 버전을 설치합니다.${NC}"

# PyTorch 최신 버전 설치 (MPS 지원)
pip install torch torchvision torchaudio

# PyTorch MPS 지원 확인
echo -e "\n${YELLOW}PyTorch MPS 지원 확인 중...${NC}"
python3 -c "
import torch
print('PyTorch 버전:', torch.__version__)
if torch.backends.mps.is_available():
    if torch.backends.mps.is_built():
        print('✅ MPS (Metal Performance Shaders) 사용 가능!')
        print('   Apple Silicon GPU 가속을 사용할 수 있습니다.')
    else:
        print('⚠️ MPS가 빌드되지 않았습니다.')
else:
    print('⚠️ MPS를 사용할 수 없습니다.')
"

# 6. 필수 패키지 설치
echo -e "\n${YELLOW}6. 필수 패키지 설치 중...${NC}"

# 기본 패키지 설치
echo -e "${YELLOW}기본 패키지 설치 중...${NC}"
pip install numpy

# Gymnasium 및 Atari 환경 설치
echo -e "${YELLOW}Gymnasium 및 Atari 환경 설치 중...${NC}"
pip install gymnasium
pip install "gymnasium[atari,accept-rom-license]"
pip install ale-py

# 이미지 처리 패키지 설치
echo -e "${YELLOW}이미지 처리 패키지 설치 중...${NC}"
pip install Pillow imageio imageio-ffmpeg

# 7. macOS Apple Silicon 추가 설정
echo -e "\n${YELLOW}7. Apple Silicon 추가 최적화 설정 중...${NC}"

# SDL2 설치 확인 (Atari 렌더링용)
if ! command -v brew &> /dev/null; then
    echo -e "${YELLOW}Homebrew가 설치되어 있지 않습니다.${NC}"
    echo -e "${YELLOW}SDL2를 설치하려면 Homebrew를 먼저 설치해주세요:${NC}"
    echo -e "${CYAN}/bin/bash -c \"\$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)\"${NC}"
else
    echo -e "${YELLOW}SDL2 설치 확인 중...${NC}"
    if ! brew list sdl2 &> /dev/null; then
        echo -e "${YELLOW}SDL2 설치 중...${NC}"
        brew install sdl2
    else
        echo -e "${GREEN}SDL2가 이미 설치되어 있습니다.${NC}"
    fi
fi

# 8. 환경 변수 설정 (Apple Silicon 최적화)
echo -e "\n${YELLOW}8. Apple Silicon 최적화 환경 변수 설정 중...${NC}"
export PYTORCH_ENABLE_MPS_FALLBACK=1  # MPS에서 지원하지 않는 연산은 CPU로 fallback
echo -e "${GREEN}MPS fallback 활성화됨${NC}"

# 9. 설치 확인
echo -e "\n${YELLOW}9. 설치된 패키지 확인 중...${NC}"
pip list | grep -E "(torch|gymnasium|numpy|Pillow|imageio|ale-py)" || true

# 10. 환경 테스트
echo -e "\n${YELLOW}10. 환경 테스트 중...${NC}"
python3 -c "
import torch
import gymnasium as gym
import numpy as np
from PIL import Image
import ale_py

print('=== 환경 정보 ===')
print('PyTorch 버전:', torch.__version__)
print('Gymnasium 버전:', gym.__version__)
print('NumPy 버전:', np.__version__)
print('ALE-Py 버전:', ale_py.__version__)

print('\n=== 디바이스 정보 ===')
if torch.backends.mps.is_available() and torch.backends.mps.is_built():
    print('✅ MPS (Metal Performance Shaders) 사용 가능')
    device = torch.device('mps')
    print(f'   선택된 디바이스: {device}')
    # MPS 테스트
    test_tensor = torch.randn(10, 10, device=device)
    print('   MPS 텐서 생성 테스트: 성공')
elif torch.cuda.is_available():
    print('🖥️ CUDA 사용 가능')
    device = torch.device('cuda')
    print(f'   선택된 디바이스: {device}')
else:
    print('💻 CPU 모드')
    device = torch.device('cpu')
    print(f'   선택된 디바이스: {device}')

print('\n✅ 환경 테스트 성공!')
"

# 11. 실행 옵션 제공
echo -e "\n${GREEN}=== 환경 설정 완료! ===${NC}"
echo -e "${CYAN}Apple Silicon M4 Pro에 최적화된 환경이 준비되었습니다.${NC}"
echo -e "\n실행 옵션을 선택하세요:"
echo -e "1) Apple Silicon 최적화 전체 학습 실행 (2000 에피소드)"
echo -e "2) Apple Silicon 최적화 테스트 실행 (100 에피소드)"
echo -e "3) 빠른 테스트 실행 (10 에피소드)"
echo -e "4) 성능 벤치마크 실행 (50 에피소드)"
echo -e "5) 환경만 설정하고 종료"

read -r choice

case $choice in
    1)
        echo -e "\n${YELLOW}Apple Silicon 최적화 전체 학습을 시작합니다...${NC}"
        echo -e "${CYAN}MPS를 사용하여 GPU 가속이 적용됩니다.${NC}"
        python3 deep_convolutional_q_learning_for_pac_man_apple_silicon.py
        ;;
    2)
        echo -e "\n${YELLOW}Apple Silicon 최적화 테스트 실행 (100 에피소드)...${NC}"
        # 테스트용 코드 생성 (100 에피소드만 실행)
        sed 's/number_episodes = 2000/number_episodes = 100/' deep_convolutional_q_learning_for_pac_man_apple_silicon.py > test_pacman_dcqn_m4.py
        python3 test_pacman_dcqn_m4.py
        rm test_pacman_dcqn_m4.py
        ;;
    3)
        echo -e "\n${YELLOW}빠른 테스트 실행 (10 에피소드)...${NC}"
        # 빠른 테스트용 코드 생성 (10 에피소드만 실행)
        sed 's/number_episodes = 2000/number_episodes = 10/' deep_convolutional_q_learning_for_pac_man_apple_silicon.py > quick_test_pacman_dcqn_m4.py
        python3 quick_test_pacman_dcqn_m4.py
        rm quick_test_pacman_dcqn_m4.py
        ;;
    4)
        echo -e "\n${YELLOW}성능 벤치마크 실행 중...${NC}"
        python3 -c "
import time
import torch
import numpy as np

print('=== Apple Silicon M4 Pro 성능 벤치마크 ===\n')

# 디바이스 설정
if torch.backends.mps.is_available() and torch.backends.mps.is_built():
    device = torch.device('mps')
    print(f'디바이스: MPS (Metal Performance Shaders)\n')
else:
    device = torch.device('cpu')
    print(f'디바이스: CPU\n')

# 벤치마크 테스트
sizes = [(32, 3, 128, 128), (64, 3, 128, 128), (128, 3, 128, 128)]
for size in sizes:
    print(f'텐서 크기: {size}')
    
    # 랜덤 텐서 생성
    x = torch.randn(size, device=device)
    
    # Conv2d 연산 테스트
    conv = torch.nn.Conv2d(3, 32, kernel_size=8, stride=4).to(device)
    
    # 워밍업
    for _ in range(10):
        _ = conv(x)
    
    # 실제 측정
    if device.type == 'mps':
        torch.mps.synchronize()  # MPS 동기화
    
    start = time.time()
    for _ in range(100):
        output = conv(x)
    
    if device.type == 'mps':
        torch.mps.synchronize()  # MPS 동기화
    
    elapsed = time.time() - start
    
    print(f'  100회 Conv2d 연산 시간: {elapsed:.3f}초')
    print(f'  평균 연산 시간: {elapsed*10:.3f}ms\n')

print('벤치마크 완료!')
"
        
        # 50 에피소드 벤치마크 실행
        echo -e "\n${YELLOW}50 에피소드 학습 벤치마크 실행...${NC}"
        sed 's/number_episodes = 2000/number_episodes = 50/' deep_convolutional_q_learning_for_pac_man_apple_silicon.py > benchmark_pacman_dcqn_m4.py
        python3 benchmark_pacman_dcqn_m4.py
        rm benchmark_pacman_dcqn_m4.py
        ;;
    5)
        echo -e "\n${GREEN}환경 설정이 완료되었습니다.${NC}"
        echo -e "다음 명령어로 가상환경을 활성화할 수 있습니다:"
        echo -e "${YELLOW}source $VENV_NAME/bin/activate${NC}"
        echo -e "\nApple Silicon 최적화 코드를 실행하려면:"
        echo -e "${YELLOW}python3 deep_convolutional_q_learning_for_pac_man_apple_silicon.py${NC}"
        echo -e "\n${CYAN}💡 팁: MPS를 사용하면 CPU보다 2-3배 빠른 학습이 가능합니다.${NC}"
        ;;
    *)
        echo -e "${RED}잘못된 선택입니다.${NC}"
        ;;
esac

echo -e "\n${GREEN}스크립트가 완료되었습니다!${NC}"

# 가상환경 활성화 상태 유지를 위한 메시지
if [[ "$choice" != "5" ]]; then
    echo -e "\n${YELLOW}참고: 가상환경은 여전히 활성화되어 있습니다.${NC}"
    echo -e "비활성화하려면: ${YELLOW}deactivate${NC}"
    echo -e "\n${CYAN}🎮 Happy Training with Apple Silicon M4 Pro!${NC}"
fi