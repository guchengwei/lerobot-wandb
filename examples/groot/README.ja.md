# SO-101のお手本とGR00Tの予測をW&Bで見る

[English](./README.md)

左のアームとグリッパーは、学習に使わなかった 1 エピソードの実測関節位置で動きます。右は、同じエピソードのカメラ画像、タスク指示、関節状態から GR00T が出した予測です。予測したチャンクは、そのまま順に再生します。次のチャンクでは、お手本の観測を再びモデルに渡します。

### 1. お手本と関節の単位を一度設定する

このディレクトリの `holdout.json` に、使っている GR00T の版（`"1.7"` または `"1.5"`）、GR00T が読める評価データセットのパス、エピソード ID を書きます。相対パスは、その JSON がある場所から解決します。データは SO-101 のアーム 5 軸（`single_arm`）とグリッパー 1 軸（`gripper`）で、絶対関節目標にデコードされたものを使います。既定の `embodiment` は `new_embodiment` です。N1.5 の `data_config` の既定は `so100` です。学習で別の設定を使ったときは、JSON の `embodiment` と N1.5 の `data_config` を変えてください。

このディレクトリで次を実行すると、公開されている SO-101 の 3D モデルを取得できます。

```bash
git clone --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie
git -C mujoco_menagerie sparse-checkout set robotstudio_so101
git -C mujoco_menagerie checkout 79a68d43c43bf2a2b281495be4c0fe7759506db2
```

`calibration.json` の 6 関節は、肩の旋回、肩の上下、肘、手首の上下、手首の回転、グリッパーの順です。変換は「データセットの値 = MJCF の関節角（ラジアン）× scale + offset」です。同梱の値は、MJCF と同じラジアン、符号、原点で記録した場合の例です。実機では、記録時のキャリブレーションを使い、グリッパーの開閉方向も合わせてください。

使っている GR00T 環境に `mujoco>=3.8,<4`、`Pillow>=10.1`、libx264 対応の FFmpeg を入れてください。推論は GR00T が普段使う GPU で行います。その環境から、このリポジトリの `src` を import できるようにします。

```bash
python -m pip install 'mujoco>=3.8,<4' 'Pillow>=10.1'
export PYTHONPATH="/absolute/path/to/lerobot-wandb/src${PYTHONPATH:+:$PYTHONPATH}"
```

### 2. 学習済みチェックポイントを 1 つ試す

コンパニオン側の環境で次を実行します。指定した GR00T の Python が推論と描画を行い、MP4 を手元に書き出します。

```bash
lerobot-wandb groot video --config ./holdout.json \
  --groot-python /path/to/groot-env/bin/python \
  --checkpoint /path/to/checkpoint-500 --step 500 --output ./preview.mp4
```

### 3. 学習中に 500 ステップごとに記録する

GR00T のいつもの W&B ログを有効にします。Trainer を作ったあと、既存の `CheckpointFormatCallback` の次に下のコールバックを足します。N1.7 では `gr00t/experiment/experiment.py`、N1.5 では `gr00t/experiment/runner.py` の `trainer.add_callback` を探してください。

```python
from lerobot_wandb.groot.callback import HoldoutVideoCallback

trainer.add_callback(HoldoutVideoCallback("/absolute/path/to/holdout.json", every_steps=500))
```

500、1000、1500 ステップでチェックポイントを保存し、推論と MP4 の作成が終わってから学習を続けます。それ以外のタイミングで保存されたチェックポイントには動画を付けません。`every_steps` を省くと、Trainer がもともと保存するタイミングで記録します。推論プロセスは、学習に使っている GPU にもう 1 つモデルを読み込みます。

W&B で学習中の Run の **Charts** を開き、`valid/trajectory_video` を再生します。動画の右上にある「Step 500」のような数字が、その予測に使ったチェックポイントの学習ステップです。W&B のメディアパネルの Step は、Run にログした順番です。動画の中の数字とずれることがあります。

Project の **Workspace** を自分で組んでいるときは、**Add panels** から **Media Browser** を追加し、`valid/trajectory_video` を選びます。学習側が `train/loss` と `valid/loss` を記録しているなら、折れ線の横軸を `train/global_step` にしてください。動画に出ている学習ステップの loss を読めます。
