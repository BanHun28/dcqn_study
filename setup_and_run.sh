#!/bin/bash

# 팩맨 Deep Convolutional Q-Learning 환경 설정 및 실행 스크립트
# 이 스크립트는 가상환경을 생성하고 필요한 패키지를 설치한 후 코드를 실행합니다

# 색상 정의 (터미널 출력을 보기 쉽게)
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 에러 발생 시 스크립트 중단
set -e

echo -e "${GREEN}=== 팩맨 DCQN 환경 설정 시작 ===${NC}"

# 1. Python 버전 확인
echo -e "\n${YELLOW}1. Python 버전 확인 중...${NC}"
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}Python3가 설치되어 있지 않습니다. Python 3.8 이상을 설치해주세요.${NC}"
    exit 1
fi

python_version=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
echo -e "현재 Python 버전: ${GREEN}$python_version${NC}"

# 2. 가상환경 생성
VENV_NAME="pacman_dcqn_env"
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
pip install --upgrade pip

# 5. 필수 패키지 설치
echo -e "\n${YELLOW}5. 필수 패키지 설치 중...${NC}"

# 기본 패키지 설치
echo -e "${YELLOW}기본 딥러닝 패키지 설치 중...${NC}"
pip install numpy torch torchvision

# Gymnasium 및 Atari 환경 설치
echo -e "${YELLOW}Gymnasium 및 Atari 환경 설치 중...${NC}"
pip install gymnasium
pip install "gymnasium[atari,accept-rom-license]"

# 이미지 처리 패키지 설치
echo -e "${YELLOW}이미지 처리 패키지 설치 중...${NC}"
pip install Pillow imageio imageio-ffmpeg

# macOS에서 추가로 필요할 수 있는 패키지
if [[ "$OSTYPE" == "darwin"* ]]; then
    echo -e "${YELLOW}macOS 환경에서 추가 패키지 설치 중...${NC}"
    # SDL2 관련 패키지 (Atari 렌더링용)
    if ! command -v brew &> /dev/null; then
        echo -e "${YELLOW}Homebrew가 설치되어 있지 않습니다. SDL2를 수동으로 설치해야 할 수 있습니다.${NC}"
    else
        echo -e "${YELLOW}SDL2 설치 확인 중...${NC}"
        if ! brew list sdl2 &> /dev/null; then
            brew install sdl2
        fi
    fi
fi

# 6. 설치 확인
echo -e "\n${YELLOW}6. 설치된 패키지 확인 중...${NC}"
pip list | grep -E "(torch|gymnasium|numpy|Pillow|imageio)"

# 7. 환경 테스트
echo -e "\n${YELLOW}7. 환경 테스트 중...${NC}"
python3 -c "
import torch
import gymnasium as gym
import numpy as np
from PIL import Image
print('PyTorch 버전:', torch.__version__)
print('CUDA 사용 가능:', torch.cuda.is_available())
print('Gymnasium 버전:', gym.__version__)
print('환경 테스트 성공!')
"

# 8. 실행 옵션 제공
echo -e "\n${GREEN}=== 환경 설정 완료! ===${NC}"
echo -e "\n실행 옵션을 선택하세요:"
echo -e "1) 전체 학습 실행 (2000 에피소드)"
echo -e "2) 테스트 실행 (10 에피소드)"
echo -e "3) 환경만 설정하고 종료"

read -r choice

case $choice in
    1)
        echo -e "\n${YELLOW}전체 학습을 시작합니다...${NC}"
        python3 deep_convolutional_q_learning_for_pac_man_complete_code.py
        ;;
    2)
        echo -e "\n${YELLOW}테스트 실행을 위한 수정된 코드를 생성합니다...${NC}"
        # 테스트용 코드 생성 (10 에피소드만 실행)
        sed 's/number_episodes = 2000/number_episodes = 10/' deep_convolutional_q_learning_for_pac_man_complete_code.py > test_pacman_dcqn.py
        python3 test_pacman_dcqn.py
        rm test_pacman_dcqn.py
        ;;
    3)
        echo -e "\n${GREEN}환경 설정이 완료되었습니다.${NC}"
        echo -e "다음 명령어로 가상환경을 활성화할 수 있습니다:"
        echo -e "${YELLOW}source $VENV_NAME/bin/activate${NC}"
        echo -e "\n코드를 실행하려면:"
        echo -e "${YELLOW}python3 deep_convolutional_q_learning_for_pac_man_complete_code.py${NC}"
        ;;
    *)
        echo -e "${RED}잘못된 선택입니다.${NC}"
        ;;
esac

echo -e "\n${GREEN}스크립트가 완료되었습니다!${NC}"

# 가상환경 활성화 상태 유지를 위한 메시지
if [[ "$choice" != "3" ]]; then
    echo -e "\n${YELLOW}참고: 가상환경은 여전히 활성화되어 있습니다.${NC}"
    echo -e "비활성화하려면: ${YELLOW}deactivate${NC}"
fi