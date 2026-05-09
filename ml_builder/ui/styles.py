"""
Color constants for use in Python drawing code (node painter, scene background, etc.).
All values are kept in sync with the active theme via Colors.update().
"""

from .themes import get_default_theme

# Seed with default dark theme at import time
_default_colors = get_default_theme().colors


class Colors:
    """Dynamic color palette — call Colors.update(theme.colors) on every theme change."""

    BACKGROUND_PRIMARY = _default_colors.background_primary
    BACKGROUND_SECONDARY = _default_colors.background_secondary
    BACKGROUND_TERTIARY = _default_colors.background_tertiary
    BORDER_LIGHT = _default_colors.border_light
    BORDER_MEDIUM = _default_colors.border_medium
    TEXT_PRIMARY = _default_colors.text_primary
    TEXT_SECONDARY = _default_colors.text_secondary
    TEXT_DISABLED = _default_colors.text_disabled
    ACCENT_PRIMARY = _default_colors.accent_primary
    ACCENT_SECONDARY = _default_colors.accent_secondary
    ACCENT_HOVER = _default_colors.accent_hover
    NODE_BACKGROUND = _default_colors.node_background
    NODE_BACKGROUND_SELECTED = _default_colors.node_background_selected
    NODE_BORDER = _default_colors.node_border
    NODE_BORDER_SELECTED = _default_colors.node_border_selected
    NODE_SHADOW = _default_colors.node_shadow
    PORT_INPUT = _default_colors.port_input
    PORT_OUTPUT = _default_colors.port_output
    PORT_HOVER = _default_colors.port_hover
    CONNECTION_NORMAL = _default_colors.connection_normal
    CONNECTION_HOVER = _default_colors.connection_hover
    CONNECTION_ACTIVE = _default_colors.connection_active
    STATUS_SUCCESS = _default_colors.status_success
    STATUS_ERROR = _default_colors.status_error
    STATUS_WARNING = _default_colors.status_warning
    STATUS_RUNNING = _default_colors.status_running

    @classmethod
    def update(cls, theme_colors) -> None:
        """Sync all color constants to the given ThemeColors object."""
        cls.BACKGROUND_PRIMARY = theme_colors.background_primary
        cls.BACKGROUND_SECONDARY = theme_colors.background_secondary
        cls.BACKGROUND_TERTIARY = theme_colors.background_tertiary
        cls.BORDER_LIGHT = theme_colors.border_light
        cls.BORDER_MEDIUM = theme_colors.border_medium
        cls.TEXT_PRIMARY = theme_colors.text_primary
        cls.TEXT_SECONDARY = theme_colors.text_secondary
        cls.TEXT_DISABLED = theme_colors.text_disabled
        cls.ACCENT_PRIMARY = theme_colors.accent_primary
        cls.ACCENT_SECONDARY = theme_colors.accent_secondary
        cls.ACCENT_HOVER = theme_colors.accent_hover
        node_bg = _ensure_visible_node_color(
            theme_colors.node_background,
            theme_colors.background_primary,
            minimum_distance=24,
        )
        cls.NODE_BACKGROUND = node_bg
        cls.NODE_BACKGROUND_SELECTED = _ensure_visible_node_color(
            theme_colors.node_background_selected,
            node_bg,
            minimum_distance=26,
        )
        cls.NODE_BORDER = _ensure_visible_node_color(
            theme_colors.node_border,
            cls.NODE_BACKGROUND,
            minimum_distance=32,
        )
        cls.NODE_BORDER_SELECTED = theme_colors.node_border_selected
        cls.NODE_SHADOW = theme_colors.node_shadow
        cls.PORT_INPUT = theme_colors.port_input
        cls.PORT_OUTPUT = theme_colors.port_output
        cls.PORT_HOVER = theme_colors.port_hover
        cls.CONNECTION_NORMAL = theme_colors.connection_normal
        cls.CONNECTION_HOVER = theme_colors.connection_hover
        cls.CONNECTION_ACTIVE = theme_colors.connection_active
        cls.STATUS_SUCCESS = theme_colors.status_success
        cls.STATUS_ERROR = theme_colors.status_error
        cls.STATUS_WARNING = theme_colors.status_warning
        cls.STATUS_RUNNING = theme_colors.status_running


# Keep MODERN_STYLESHEET for any legacy imports
MODERN_STYLESHEET = get_default_theme().get_stylesheet()


def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    value = value.strip()
    if value.startswith("#"):
        value = value[1:]
    if len(value) != 6:
        return (0, 0, 0)
    try:
        return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))
    except ValueError:
        return (0, 0, 0)


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*(max(0, min(255, v)) for v in rgb))


def _luminance(rgb: tuple[int, int, int]) -> float:
    r, g, b = rgb
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _color_distance(a: tuple[int, int, int], b: tuple[int, int, int]) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


def _ensure_visible_node_color(
    foreground: str,
    background: str,
    minimum_distance: float = 52,
) -> str:
    """Nudge a node color away from its background when a theme makes them too close."""
    fg = _hex_to_rgb(foreground)
    bg = _hex_to_rgb(background)
    if _color_distance(fg, bg) >= minimum_distance:
        return foreground

    direction = 1 if _luminance(bg) < 128 else -1
    adjusted = fg
    for amount in (28, 44, 60, 76):
        adjusted = tuple(channel + direction * amount for channel in fg)
        if _color_distance(
            tuple(max(0, min(255, c)) for c in adjusted),
            bg,
        ) >= minimum_distance:
            break
    return _rgb_to_hex(adjusted)
