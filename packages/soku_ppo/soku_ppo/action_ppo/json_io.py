"""状态展示允许跳过一次发布，检查点合同等必要文件仍须写入成功。"""
import json
import os
import time


def write_json(path, data):
    optional = path.name == "status.json"
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    if optional:
        data = dict(data, published_at=time.time(), status_write_skips=write_json.status_skips)
    try:
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        for attempt in range(3 if optional else 20):
            try:
                temporary.replace(path)
                return True
            except PermissionError:
                if attempt == (2 if optional else 19):
                    raise
                time.sleep(.002 if optional else .01)
    except OSError:
        if not optional:
            raise
        # Windows 读者未开放 FILE_SHARE_DELETE 时原子替换会失败；展示文件不能中断采样。
        write_json.status_skips += 1
        return False
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


write_json.status_skips = 0
