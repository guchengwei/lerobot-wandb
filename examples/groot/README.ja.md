# SO-101のお手本とGR00Tの予測をW&Bで見る

[English](./README.md)

左のアームとグリッパーは、学習から取り分けておいた1エピソードの実測関節位置で動きます。右は、同じエピソードのカメラ画像・タスク指示・関節状態をGR00Tに見せて得た予測です。各チャンクの予測は順にそのまま再生し、次のチャンクではお手本の観測を再びモデルに渡します。

### 1. お手本と関節の単位を一度設定する

このディレクトリの `holdout.json` に、使用中のGR00Tの版（`"1.7"` または `"1.5"`）、GR00Tで読み込める評価データのディレクトリ、エピソードIDを指定します。相対パスは各JSONファイルの場所を基準にします。対象はSO-101のアーム5軸（`single_arm`）とグリッパー1軸（`gripper`）を絶対関節目標で表したデータです。既定は `new_embodiment`、N1.5では `so100` です。学習時に別の設定を使った場合はJSONの `embodiment` とN1.5の `data_config` に指定します。

このディレクトリで以下を実行すると、公開されているSO-101の3Dモデルを使えます。

```bash
git clone --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie
git -C mujoco_menagerie sparse-checkout set robotstudio_so101
git -C mujoco_menagerie checkout 79a68d43c43bf2a2b281495be4c0fe7759506db2
```

`calibration.json` の6関節は、肩の旋回・肩の上下・肘・手首の上下・手首の回転・グリッパーの順です。変換式は「データセットの値 = MJCFの関節角（ラジアン）× scale + offset」です。同梱の値はMJCFと同じラジアン・符号・原点で記録した場合の例です。実機では記録時のキャリブレーションを使い、開閉方向も合わせてください。

使用中のGR00T環境に `mujoco>=3.8,<4`、`Pillow>=10.1` とlibx264対応のFFmpegコマンドを用意します。GPUはGR00Tの通常の推論に使用します。このリポジトリの `src` をGR00T環境から読み込めるようにします。

```bash
python -m pip install 'mujoco>=3.8,<4' 'Pillow>=10.1'
export PYTHONPATH="/absolute/path/to/lerobot-wandb/src${PYTHONPATH:+:$PYTHONPATH}"
```

### 2. 学習済みチェックポイントを1つ試す

既存のコンパニオン環境で次のコマンドを実行すると、指定したGR00T環境が予測を計算し、手元にMP4を生成します。

```bash
lerobot-wandb groot video --config ./holdout.json \
  --groot-python /path/to/groot-env/bin/python \
  --checkpoint /path/to/checkpoint-500 --step 500 --output ./preview.mp4
```

### 3. 学習中に500ステップごとに記録する

GR00Tの通常のW&Bログを有効にし、Trainerを作った後、既存の `CheckpointFormatCallback` の次に以下を追加します。N1.7では `gr00t/experiment/experiment.py`、N1.5では `gr00t/experiment/runner.py` の `trainer.add_callback` が目印です。

```python
from lerobot_wandb.groot.callback import HoldoutVideoCallback

trainer.add_callback(HoldoutVideoCallback("/absolute/path/to/holdout.json", every_steps=500))
```

500、1000、1500…ステップでチェックポイントを保存し、推論とMP4作成を終えてから学習を続けます。他の時点で通常のチェックポイントが保存されても動画は追加されません。`every_steps` を省くと、通常のチェックポイントを保存するたびに記録します。推論プロセスは学習中のGPUにモデルをもう1つ読み込みます。

W&Bで学習中のRunの **Charts** を開き、`valid/trajectory_video` を再生します。各動画の右上にある「Step 500」などの数字が、予測に使ったチェックポイントの学習ステップです。W&Bのメディアパネルに表示される「Step」はRunにログした順番を表すため、動画内の数字と異なることがあります。

Projectの **Workspace** を手動で構成している場合は、**Add panels** から **Media Browser** を追加し、`valid/trajectory_video` を選びます。学習側が `train/loss` と `valid/loss` を記録している場合は、それぞれの折れ線グラフの横軸を `train/global_step` にすると、動画と同じ学習ステップの値を読めます。
