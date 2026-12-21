"""复现近远A位置差的x87减法及float32落盘舍入，不依赖Python默认舍入模式。"""
from fractions import Fraction
import math


def _power(exponent):
    return Fraction(1 << exponent) if exponent >= 0 else Fraction(1, 1 << -exponent)


def _round_binary(value, precision, mode, minimum_quantum=None):
    if not value:
        return value
    magnitude = abs(value)
    exponent = magnitude.numerator.bit_length()-magnitude.denominator.bit_length()
    if magnitude < _power(exponent):
        exponent -= 1
    quantum = exponent-precision+1
    if minimum_quantum is not None:
        quantum = max(quantum, minimum_quantum)
    unit = _power(quantum)
    scaled = magnitude/unit
    integer, remainder = divmod(scaled.numerator, scaled.denominator)
    if mode == 0:
        twice = remainder*2
        increment = twice > scaled.denominator or twice == scaled.denominator and integer & 1
    else:
        increment = bool(remainder) and (mode == 1 and value < 0 or mode == 2 and value > 0)
    rounded = (integer+int(increment))*unit
    return rounded if value > 0 else -rounded


def distance_at_input(left, right, control_word):
    if not math.isfinite(left) or not math.isfinite(right):
        raise ValueError("非有限位置未纳入有效对局距离核验")
    precision = {0: 24, 2: 53, 3: 64}.get((control_word >> 8) & 3)
    if precision is None:
        raise ValueError("保留的x87精度控制编码不能假定为正常模式")
    mode = (control_word >> 10) & 3
    exact = Fraction.from_float(left)-Fraction.from_float(right)
    extended = _round_binary(exact, precision, mode)
    stored = _round_binary(extended, 24, mode, -149)
    maximum = ((1 << 24)-1)*_power(104)
    if abs(stored) > maximum:
        infinite = mode == 0 or mode == 1 and stored < 0 or mode == 2 and stored > 0
        return math.inf if infinite else float(maximum)
    # 原生随后FABS，零的符号及减法方向不影响该距离结果。
    return abs(float(stored))
