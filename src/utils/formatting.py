def format_inr(amount: float, decimals: int = 0) -> str:
    """Format a number in Indian Rupee comma style (e.g., 112500 -> ₹1,12,500)."""
    if amount is None:
        return "N/A"
    sign = "-" if amount < 0 else ""
    abs_val = abs(float(amount))
    if decimals > 0:
        formatted = f"{abs_val:.{decimals}f}"
        int_part, dec_part = formatted.split(".")
        dec_str = f".{dec_part}"
    else:
        int_part = str(round(abs_val))
        dec_str = ""

    if len(int_part) <= 3:
        grouped = int_part
    else:
        last_three = int_part[-3:]
        rest = int_part[:-3]
        parts = []
        while len(rest) > 2:
            parts.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            parts.append(rest)
        grouped = ",".join(reversed(parts)) + "," + last_three

    return f"{sign}₹{grouped}{dec_str}"


def format_pct(value: float, decimals: int = 1) -> str:
    """Format percentage with explicit +/- sign (e.g., +5.4%)."""
    if value is None:
        return "N/A"
    sign = "+" if value > 0 else ""
    return f"{sign}{value:.{decimals}f}%"