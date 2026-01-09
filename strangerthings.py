
import cv2
import numpy as np

# ===================== CONFIG =====================
OVERLAY_PATH = "will.jpg"    # top image
UNDERLAY_PATH = "vecna.jpg"  # bottom image
RADIUS = 10                     # spotlight radius (pixels)
FEATHER = 20                    # soft edge width (pixels)
WINDOW_NAME = "Underlay reveal (move mouse) - press 'q' to quit"
# ==================================================

def main():
    overlay = cv2.imread(OVERLAY_PATH, cv2.IMREAD_COLOR)
    underlay = cv2.imread(UNDERLAY_PATH, cv2.IMREAD_COLOR)
    if overlay is None or underlay is None:
        raise FileNotFoundError("Check OVERLAY_PATH and UNDERLAY_PATH.")

    # Make both images the same size (use the smaller common size)
    h = min(overlay.shape[0], underlay.shape[0])
    w = min(overlay.shape[1], underlay.shape[1])
    overlay = cv2.resize(overlay, (w, h), interpolation=cv2.INTER_AREA)
    underlay = cv2.resize(underlay, (w, h), interpolation=cv2.INTER_AREA)

    # Precompute coordinate grids for fast distance calculations
    yy, xx = np.ogrid[:h, :w]

    # Shared state for the mouse callback
    state = {
        "cursor": (w // 2, h // 2),  # start at center
        "dirty": True,                # signals re-render needed
        "output": overlay.copy()
    }

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_MOUSEMOVE:
            state["cursor"] = (x, y)
            state["dirty"] = True

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)

    while True:
        if state["dirty"]:
            cx, cy = state["cursor"]
            # Distance from cursor for every pixel
            dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)

            # Mask goes from 1 (fully show underlay) at center to 0 (show overlay) outside feathered edge
            # Inside hard radius: mask=1; Outside (radius+feather): mask=0; Smoothly blended in between
            mask = np.clip((RADIUS + FEATHER - dist) / FEATHER, 0.0, 1.0)
            mask = mask[..., None]  # shape (h, w, 1) for broadcasting over color channels

            blended = underlay * mask + overlay * (1 - mask)
            state["output"] = blended.astype(np.uint8)
            state["dirty"] = False

        cv2.imshow(WINDOW_NAME, state["output"])
        key = cv2.waitKey(10) & 0xFF
        if key == ord('q') or key == 27:  # 'q' or ESC to quit
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
