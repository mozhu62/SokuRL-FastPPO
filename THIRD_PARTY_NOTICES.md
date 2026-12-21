# Third-Party Notices & Disclaimers

## Legal & Fair-Play Notice

1. **No Copyrighted Game Files Included**: This repository contains **zero** game executables (`th123.exe`), game asset archives (`*.dat`), third-party closed-source AI scripts (`*.ai`), or private player replay files (`*.rep`). Users must supply their own legitimate copy of *Touhou Hisoutensoku* (`th123 1.10a`).
2. **Research & Offline Use Only**: All training harnesses, memory bridges, and live inference tools in this repository are strictly intended for **reinforcement learning research**, **offline `VS COM` / local `VS PLAYER` testing**, and **consenting private matches**. Do **not** use automated bots in public multiplayer lobbies where automation is prohibited.

---

## Community & Open-Source Acknowledgments

This project builds upon and draws inspiration from the Touhou Hisoutensoku modding and fighting-game RL research communities:

- **SokuLib** ([SokuDev/SokuLib](https://github.com/SokuDev/SokuLib)) — C++ memory structures and modding SDK headers referenced when building native game hooks (`SokuFastTrain.cpp`).
- **th123_ai** ([click3/th123_ai](https://github.com/click3/th123_ai)) — External Lua-based AI framework referenced for offline opponent evaluation (Lua 5.1.4 MIT License). No third-party `.ai` character scripts are redistributed in this repository.
- **NoFumoNoWork/SokuRL** ([github.com/NoFumoNoWork/SokuRL](https://github.com/NoFumoNoWork/SokuRL)) — Community insights on headless native acceleration and cross-opponent gradient interference in `th123`.
- **duyingg/soku-replay-lab** ([github.com/duyingg/soku-replay-lab](https://github.com/duyingg/soku-replay-lab)) — Community reference on deterministic battle heap snapshots (`NativeCheckpoint`).
- **CraftOldWang/SokuAI** ([github.com/CraftOldWang/SokuAI](https://github.com/CraftOldWang/SokuAI)) — Community exploration of high-Elo BC and snapshot-based GRPO.
- **vladfi1/slippi-ai** ([github.com/vladfi1/slippi-ai](https://github.com/vladfi1/slippi-ai)) — Fighting-game RL architecture and reaction-delay methodology.
- **PyTorch**, **NumPy**, **FastAPI**, **Uvicorn** — Core Python scientific computing and web stack.
