# Training polar12 on racc and Young

`train_job.sh` runs one fine-tune on one GPU, using the same `run_train12.py` as `../smoke.sh`. Its header documents the environment variables: `PY`, `WORK`, `NAME`, `MODE=smoke|train`, `EPOCHS` (default 20), `NPT` (number of replay frames, default 2000), `POLAR12_FREEZE=1` (train only the 12 Å branch) and `TRAIN_DIR` (the directory holding train/valid.xyz, default `polar12/cluster/data`; replay always comes from `data/`). It is resumable with `--restart_latest`.

Data sets here: `data/` holds the MBE labels with ddc held out, `data_comtout/` holds them with comt held out (runs 3/4), and `data_scan/` holds the MBE labels plus the scans, with ddc held out (runs 5/6). Fetched models and logs go in `runs/<NAME>/`.

## racc (only through the user's control master)

racc can't be reached directly from the Mac. The user opens an ARC-hopped ssh master with its socket at `~/.ssh/cm-racc`. Before any racc command, run `ssh -O check -o ControlPath=~/.ssh/cm-racc x`. If no master is live, stop and tell the user: no retries and no direct or ProxyJump attempts, because repeated attempts got the Mac's IP refused by ARC once. Every remote command rides the master:

```sh
ssh -n -o ConnectTimeout=15 -o BatchMode=yes -o ControlPath=~/.ssh/cm-racc racc '...'
scp -o ControlPath=~/.ssh/cm-racc <local> racc:/scratch5/gaussian/io927423/polar12/...
```

The work directory is `W=/scratch5/gaussian/io927423/polar12`, and the env python is `$W/../envs/polar12/bin/python`. Use the `gpuscavenger` partition: it has a 5-day maximum and allows one job per user. Run 5's submission, from `$W`:

```sh
sbatch -J p12s_ft_scan -p gpuscavenger --gres=gpu:1 --cpus-per-task=8 --mem=16G --time=14:00:00 \
  -o p12s_ft_scan_%j.log \
  --export=ALL,PY=$W/../envs/polar12/bin/python,WORK=$W,NAME=p12s_ft_scan,MODE=train,EPOCHS=30,TRAIN_DIR=polar12/cluster/data_scan \
  polar12/cluster/train_job.sh
```

The log is `$W/<NAME>_<jobid>.log`, and the model is `$W/runs/<NAME>/<NAME>.model`. Keep the Mac awake (`caffeinate -ims`) while a run needs checking. If the laptop sleeps the master drops: the job keeps running, but nothing can be checked or fetched until the user reopens the master.

## Young (direct ssh)

`ssh young-ng` works directly with no master needed. The work directory is `~/Scratch/polar12`, and the env python is `~/envs/polar12/bin/python`. Run 6's submission:

```sh
sbatch -J p12s_frz_scan -A allusers -p gpu --qos=freegpu --gres=gpu:1 --cpus-per-task=16 --mem=32G --time=16:00:00 \
  -o p12s_frz_scan_%j.log \
  --export=ALL,PY=$HOME/envs/polar12/bin/python,WORK=$HOME/Scratch/polar12,NAME=p12s_frz_scan,MODE=train,EPOCHS=30,POLAR12_FREEZE=1,TRAIN_DIR=polar12/cluster/data_scan \
  polar12/cluster/train_job.sh
```

## Checking and timings

```sh
sacct -j <id> -o jobid,state,elapsed -X
grep -E "Epoch [0-9]+: head: Default" <NAME>_<id>.log | tail -2   # valid RMSE in meV; x 0.0230605 for kcal/mol
```

Measured on 1002 train and 2000 replay frames: racc took 8.9 min/epoch (run 5, 30 epochs in 4 h 28 min), and Young took about 12 min/epoch (run 6, 6 h 03 min). Ask for about 1.5× that time. Never cancel a job without asking.
