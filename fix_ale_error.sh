#!/bin/bash

# ALE 에러 수정 스크립트

# 색상 정의
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${GREEN}=== ALE/MsPacman 환경 문제 해결 ===${NC}"

# 가상환경 활성화
VENV_NAME="pacman_dcqn_env"
echo -e "\n${YELLOW}가상환경 활성화 중...${NC}"
source "$VENV_NAME/bin/activate"

# 1. 현재 설치된 패키지 확인
echo -e "\n${YELLOW}1. 현재 설치된 관련 패키지 확인:${NC}"
pip list | grep -E "(gymnasium|ale-py|atari)" || echo "관련 패키지가 없습니다."

# 2. ALE 관련 패키지 재설치
echo -e "\n${YELLOW}2. ALE 관련 패키지 설치/업데이트 중...${NC}"

# 기존 패키지 제거 (충돌 방지)
echo -e "${YELLOW}기존 패키지 제거 중...${NC}"
pip uninstall -y gymnasium gymnasium[atari] ale-py

# 패키지 재설치
echo -e "${YELLOW}패키지 재설치 중...${NC}"
pip install --upgrade gymnasium
pip install --upgrade ale-py
pip install --upgrade "gymnasium[atari]"

# AutoROM 설치 (Atari ROM 자동 다운로드)
echo -e "${YELLOW}AutoROM 설치 중...${NC}"
pip install autorom
pip install "autorom[accept-rom-license]"

# 3. 사용 가능한 환경 확인
echo -e "\n${YELLOW}3. 사용 가능한 Atari 환경 확인:${NC}"
python3 -c "
import gymnasium as gym
import ale_py

# ALE 환경 등록 확인
gym.register_envs(ale_py)

# MsPacman 환경 검색
print('MsPacman 관련 환경:')
for env_id in gym.envs.registry.keys():
    if 'Pacman' in env_id:
        print(f'  - {env_id}')
"

# 4. 테스트 코드 생성
echo -e "\n${YELLOW}4. 테스트 코드 생성 중...${NC}"
cat > test_env.py << 'EOF'
import gymnasium as gym
import ale_py

# ALE 환경 등록
gym.register_envs(ale_py)

print("테스트 1: 사용 가능한 MsPacman 환경 확인")
pacman_envs = [env_id for env_id in gym.envs.registry.keys() if 'Pacman' in env_id]
print(f"발견된 Pacman 환경 수: {len(pacman_envs)}")
for env_id in pacman_envs[:5]:  # 처음 5개만 표시
    print(f"  - {env_id}")

print("\n테스트 2: 환경 생성 시도")
try:
    # 여러 가능한 환경 ID 시도
    env_ids = ['ALE/MsPacman-v5', 'MsPacman-v5', 'MsPacmanDeterministic-v4', 'ALE/MsPacman-v4']
    
    for env_id in env_ids:
        try:
            env = gym.make(env_id)
            print(f"✓ 성공: {env_id}")
            env.close()
            break
        except:
            print(f"✗ 실패: {env_id}")
except Exception as e:
    print(f"에러: {e}")

print("\n권장 환경 ID: 위에서 성공한 ID를 사용하세요.")
EOF

# 5. 테스트 실행
echo -e "\n${YELLOW}5. 환경 테스트 실행:${NC}"
python3 test_env.py

# 6. 코드 수정 제안
echo -e "\n${GREEN}=== 해결 방법 ===${NC}"
echo -e "위 테스트 결과에서 성공한 환경 ID를 사용하여 코드를 수정하세요."
echo -e "\n예시:"
echo -e "${YELLOW}env = gym.make('성공한_환경_ID', render_mode=None)${NC}"
echo -e "\n또는 코드 상단에 다음을 추가:"
echo -e "${YELLOW}import ale_py"
echo -e "gym.register_envs(ale_py)${NC}"

# 정리
rm -f test_env.py

echo -e "\n${GREEN}스크립트 완료!${NC}"