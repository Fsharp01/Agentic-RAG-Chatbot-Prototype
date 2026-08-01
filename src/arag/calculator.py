"""Deterministic financial calculator. LLMs extract operands; this computes."""

OPS = ("diff", "pct_change", "cagr", "margin", "ratio", "sum", "avg")


def calculate(op: str, a: float, b: float | None = None, years: int | None = None) -> dict:
    """Returns {'value': float, 'formula': str}. Raises ValueError on bad input."""
    if op in {"pct_change", "cagr", "margin", "ratio"} and not b:
        raise ValueError(f"operation '{op}' needs a non-zero second operand")
    match op:
        case "diff":
            value, formula = a - (b or 0), f"{a} - {b} = {a - (b or 0):,.2f}"
        case "pct_change":
            value = (a - b) / abs(b) * 100
            formula = f"({a} - {b}) / |{b}| * 100 = {value:.2f}%"
        case "cagr":
            if not years or years <= 0 or a * b <= 0:
                raise ValueError("cagr needs positive operands and years >= 1")
            value = ((a / b) ** (1 / years) - 1) * 100
            formula = f"(({a} / {b})^(1/{years}) - 1) * 100 = {value:.2f}%"
        case "margin" | "ratio":
            value = a / b * (100 if op == "margin" else 1)
            formula = f"{a} / {b}{' * 100' if op == 'margin' else ''} = {value:,.2f}"
        case "sum":
            value, formula = a + (b or 0), f"{a} + {b} = {a + (b or 0):,.2f}"
        case "avg":
            value = (a + (b or 0)) / 2
            formula = f"({a} + {b}) / 2 = {value:,.2f}"
        case _:
            raise ValueError(f"unknown operation '{op}', expected one of {OPS}")
    return {"value": value, "formula": formula}
