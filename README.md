# xArm6 도서 분류 시뮬레이션

캡스톤 디자인 팀 프로젝트 "VLA 기반 로봇팔 도서 분류 시스템"에서 제가 맡은 시뮬레이션 부분입니다. 실험실 환경을 Isaac Sim으로 옮겨 놓고, 그 안에서 xArm6가 책을 집어 맞는 서가에 꽂는 시연 앱과 Isaac Lab Mimic 데이터 증강을 만들었습니다.

![시연 앱 화면](media/demo_app.gif)

실제 시스템은 VLM이 책 표지를 보고 분류하면, 규칙 테이블로 꽂을 서가를 정하고, π0.5 VLA가 로봇을 움직이는 구조입니다. 시뮬레이션에는 VLM과 VLA를 붙이지 않았습니다. 표지 분류는 고정된 표로 대신하고, 로봇 동작은 직접 설계한 경로를 따라갑니다.

## 시연 앱

실로봇으로 시연하면 한 번 끝날 때마다 사람이 책을 제자리에 갖다 놓아야 해서, 발표 중에 여러 번 보여주기가 어렵습니다. 그래서 같은 장면을 시뮬레이션에서 몇 번이고 돌릴 수 있게 만들었고, 전시회 발표 때 이 앱으로 시연했습니다.

패널에서 이름표 배치(P1~P6)와 책(The Great Gatsby, The Wonderful Wizard of Oz, The Science of Science)을 고르고 START를 누르면, 로봇이 책을 집어 표지 확인 위치에서 잠깐 멈춘 뒤 이름표가 맞는 서가에 꽂고 돌아옵니다. RESET을 누르면 처음 상태로 돌아가고, 재생 속도와 시점(발표용 시점, 실제 카메라 3대 위치)도 바꿀 수 있습니다.

방, 책상, 격자 책꽂이, 삼각형으로 접은 이름표, 카메라 위치는 실험실 사진과 동영상을 보고 맞췄습니다.

![카메라 3대 시점](media/camera_views.jpg)

## Mimic 데이터 증강

사람이 책을 다시 놓을 때마다 위치가 조금씩 달라진다고 보고, 책 위치를 바꿔 가며 시연 데이터를 늘렸습니다.

![Mimic으로 생성한 시나리오 3개](media/mimic_3_episodes.gif)

먼저 책을 앞뒤 −3 ~ +0.5cm, 좌우 ±3cm, 회전 ±3° 범위에 무작위로 놓고 스크립트 동작을 돌려, 서가마다 성공한 시연 10개씩 총 30개를 모았습니다. 서가는 실험실처럼 고정했습니다. 이 시연을 "집어서 표지 확인 위치로 / 표지 확인 / 꽂고 놓기 / 복귀" 네 구간으로 나눈 뒤, Mimic으로 서가마다 18개씩 새 에피소드를 만들었습니다. 마지막으로 이름표 배치 6종 × 책 3권 = 18가지 조합에 3개씩 나눠 붙여 시나리오 54개를 만들었습니다. 에피소드마다 배치, 책, 목표 서가, 프롬프트(`carry the book to the left shelf` 같은 형식)를 같이 저장해 두었습니다.

![원본 시연 30개와 생성 시나리오 54개의 책 위치](media/book_placements.png)

| 항목 | 결과 |
| --- | --- |
| 생성 | 54개 (실패 0, 책 위치 54개 모두 다름) |
| 목표 서가에 삽입 | 54 / 54 |
| 집기 전에 책이 움직인 양 | 최대 0.3mm (리셋할 때 내려앉는 정도) |
| 최대 관절 속도 | 1.18 rad/s |
| 구간 연결부 최대 가속도 | 2.16 m/s² |
| 가장 길게 멈춘 시간 | 1.9초 (표지 확인 구간) |
| 에피소드 길이 | 43.9 ~ 44.3초 |

시나리오별 값은 [scenarios.csv](xarm_book/datasets/demo/scenarios.csv)에 있습니다. 생성한 데이터로 VLA를 학습시켜 보지는 못했습니다.

## 진행하면서 고친 문제들

**"성공"으로 기록된 데이터가 사실은 책을 치고 있었다.** 렌더링한 영상을 보다가 그리퍼가 집으러 들어가면서 책 윗부분을 스치는 것 같아 데이터를 다시 확인했습니다. 당시 생성한 64개가 전부 성공으로 기록돼 있었는데, 확인해 보니 모두 책이 16~21° 들렸다가 내려앉고 있었습니다. 성공 여부를 접근이 끝난 시점의 책 위치로만 판단했기 때문에, 책이 들렸다가 제자리로 돌아오면 그대로 통과했던 겁니다. 로봇의 충돌 형상을 뽑아 기록된 관절각과 맞춰 보니 아래쪽 손가락이 책 모서리를 7.3mm 파고들고 있었고, 같은 순간 책이 움직인 양(7.32mm)과도 맞았습니다. 시뮬레이터 밖에서 경유점 후보 108개를 계산해 책과 7cm 이상 떨어져 지나가는 접근 경로를 골랐고, 그 뒤로는 접근하는 동안 책이 움직였는지를 계속 확인하도록 검사 방식을 바꿨습니다. 다시 생성한 데이터에서는 책 기울어짐이 0°였습니다.

**생성된 궤적이 엉뚱한 쪽으로 돌아갔다.** Mimic으로 만든 에피소드 중 일부에서 팔이 서가 뒤쪽으로 25cm나 돌아가고 관절 속도가 3.14 rad/s까지 튀었습니다. Isaac Lab Mimic 코드를 읽어 보니, 구간마다 원본 시연을 새로 고르는 옵션이 다른 옵션(팔별 원본 선택)과 같이 켜져 있어야만 동작하는 구조였습니다. 그래서 첫 구간에서 고른 원본이 끝까지 재사용되면서 서가 위치가 다른 궤적을 따라간 것이었습니다. 두 옵션을 함께 켜고 나서는 관절 속도가 최대 1.30 rad/s, 우회 거리가 10mm 이내로 줄었습니다.

**54개인 줄 알았는데 책 위치는 18개뿐이었다.** README에 넣을 책 위치 그림을 그리다가 점이 한 색깔만 보여서 확인해 보니, 서가 3곳의 생성 결과가 같은 위치 18개에 정확히 겹쳐 있었습니다. 생성할 때 쓰는 난수 시드가 설정에 고정돼 있어서 서가별로 따로 돌려도 같은 책 위치가 뽑힌 것이었습니다. 서가마다 시드를 다르게 주고 다시 생성해 54개가 모두 다른 위치가 되도록 했습니다.

**실제 로봇보다 동작이 뚝뚝 끊겼다.** 처음 만든 동작은 들기, 세우기, 옮기기, 꽂기가 하나씩 따로 이어져서 실제 로봇 영상과 느낌이 달랐습니다. 영상과 팀원 피드백을 기준으로, 들어 올리면서 책을 세우고 표지 확인 위치까지 가는 부분을 곡선 하나로 묶고, 꽂을 때도 옆으로 이동하면서 내려가고 밀어 넣도록 겹쳐 움직이게 했습니다. 겹치는 정도는 책이 옆 책꽂이 벽과 4.8cm 이상 떨어지도록 계산해서 정했습니다. 한 번 실행하는 시간이 50초 남짓에서 44초로 줄었습니다.

이 밖에도 팔이 명령을 못 따라가던 문제(중력 보상 방식), 책이 미끄러지던 문제(집는 깊이), Mimic 구간 경계가 움직이는 도중에 잡히던 문제, 왼쪽 서가에서만 2초 넘게 멈추던 문제, 생성 속도 문제를 고쳤습니다.

## 실행 방법

NVIDIA RTX GPU가 있는 Ubuntu 22.04에서 Isaac Sim 5.1, Isaac Lab 2.3.2로 확인했습니다. 아래 명령은 Isaac Lab 폴더에서 실행하고, `<repo>`는 이 저장소를 받은 위치입니다. Isaac Lab을 가상환경에 설치했다면 `./isaaclab.sh -p` 대신 그 환경의 `python`을 써도 됩니다.

```bash
# 시연 앱
./isaaclab.sh -p <repo>/xarm_book/demo_app.py

# 창 없이 한 배치로 책 3권을 돌려 보고 삽입 결과 출력
./isaaclab.sh -p <repo>/xarm_book/run_demo.py --headless --layout P1

# 여러 시점에서 본 정지 이미지 저장
./isaaclab.sh -p <repo>/xarm_book/preview_demo_scene.py --headless --layout P3 --book science
```

Mimic 증강은 서가별로 따로 실행합니다. Isaac Sim이 한 프로세스에서 시뮬레이션을 두 번 만들지 못하기 때문입니다. 서가 3곳(`left`, `center`, `right`)을 동시에 돌려도 됩니다.

```bash
T=Xarm6-BookDemo-Insert-IK-Abs-Mimic-v0
D=<repo>/xarm_book/datasets/demo
./isaaclab.sh -p <repo>/xarm_book/collect_demo_sources.py --headless --slots left --per-slot 10
./isaaclab.sh -p <repo>/xarm_book/mimic_tool.py annotate --task $T --headless --device cpu --auto \
    --input_file $D/source_left.hdf5 --output_file $D/annotated_left.hdf5
MIMIC_SEED=1 ./isaaclab.sh -p <repo>/xarm_book/mimic_tool.py generate --task $T --headless --device cpu \
    --num_envs 18 --generation_num_trials 18 --input_file $D/annotated_left.hdf5 --output_file $D/generated_left.hdf5
# 서가 3곳이 다 끝나면
python <repo>/xarm_book/build_demo_scenarios.py
./isaaclab.sh -p <repo>/xarm_book/render_demo_episodes.py --headless
```

`mimic_tool.py`가 Isaac Lab 폴더를 못 찾으면 `ISAACLAB_PATH` 환경변수로 지정해 주세요.

## 폴더 구조

```
xarm_book/
  demo_app.py, demo_panel.py, demo_controller.py   시연 앱
  demo_scene.py, demo_content.py                    방, 가구, 이름표, 카메라, 책 표지
  demo_motion.py                                    로봇 동작 (접근, 집기, 운반, 삽입, 복귀)
  demo_env.py, scene_assets.py                      시연 환경 구성
  demo_task.py                                      Mimic 작업 설정
  collect_demo_sources.py                           원본 시연 수집
  build_demo_scenarios.py                           시나리오 54개 배정과 품질 점검
  render_demo_episodes.py, record_demo_app.py       영상 렌더링, 앱 화면 녹화
  make_readme_media.py                              README 그림 생성
  mimic_tool.py                                     Isaac Lab Mimic 도구 실행
  xarm_book_env/                                    로봇, 물리, 관측, 구간 신호
  collect_demos.py, check_quality.py                초기 단계(서가 1개) 수집과 점검
xarm_assets/usd/                                    xArm6 + 그리퍼 모델
media/                                              README 그림
```

## 한계

원본 시연은 사람이 조작한 게 아니라 스크립트로 만든 동작입니다. 로봇이 실제로 가는 곳은 서가 3곳이고 에피소드마다 다른 건 책 위치라서, 이름표 배치와 책 종류의 차이는 라벨로만 들어 있고 화면으로는 렌더링한 에피소드에서만 보입니다. 책 무게(0.2kg), 마찰, 그리퍼 힘, 카메라 높이와 화각은 실제로 재지 못해 추정한 값이고, 팔의 중력과 자기 충돌 검사는 꺼 두었습니다.

## 출처

로봇 모델은 UFACTORY [xarm_ros2](https://github.com/xArm-Developer/xarm_ros2)의 xArm6와 그리퍼 URDF를 Isaac Lab으로 변환한 것이고, 원본 라이선스는 해당 저장소를 따릅니다. 책 표지 출처는 [SOURCES.md](xarm_book/demo_textures/downloaded/SOURCES.md)에 적었습니다. 과학책 표지는 퍼블릭 도메인이 아니어서 넣지 않았고, 파일이 없으면 제목만 적힌 표지로 대신합니다.
