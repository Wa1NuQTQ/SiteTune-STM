from PySide6.QtWidgets import QDoubleSpinBox


class CompactDoubleSpinBox(QDoubleSpinBox):
    """Keep numeric precision while displaying values without redundant zeros."""

    def textFromValue(self, value: float) -> str:
        text = super().textFromValue(value)
        decimal = self.locale().decimalPoint()
        if decimal in text:
            text = text.rstrip(self.locale().zeroDigit()).rstrip(decimal)
        return text
