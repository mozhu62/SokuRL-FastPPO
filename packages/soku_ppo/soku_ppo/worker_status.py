"""无界面采样进程只发布不可变标量，训练对象仍由采样线程独占。"""


def compact_status(values):
    # 不发布列表/字典/张量引用，避免为了省拷贝而引入跨线程可变数据竞争。
    return {key: value for key, value in values.items()
            if value is None or type(value) in (str, bool, int, float)}
