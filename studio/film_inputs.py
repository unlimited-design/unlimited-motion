"""Local pose binding for cloud-planned photo films."""
import re

from .auto_stride import prepare


def prepare_input(path, topic, mode, folder, report):
    if mode == "original":
        return {}
    if mode != "auto_stride":
        raise ValueError("此带图策略不支持结构化分镜")
    folder.mkdir(exist_ok=True)
    report(5, "本机检测主体 · 自动骨骼绑定")
    rig, binding = prepare(path, folder / "stride", topic)
    if not rig:
        raise ValueError("自动骨骼绑定失败，请检查权重和站姿图。" + " ".join(binding.get("warnings", [])))
    return {"rig": rig, "binding": binding,
            "direction": -1 if re.search("向左|往左|朝左", topic) else 1,
            "run": bool(re.search(r"跑(?!道)|run|jog", topic, re.I)),
            "jump": bool(re.search("跃过|跳过|跨栏|起跳|跳跃", topic))}
