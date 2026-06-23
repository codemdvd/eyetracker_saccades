from __future__ import annotations

import csv
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import pygame


@dataclass(frozen=True)
class TargetPoint:
    target_id: int
    x_px: int
    y_px: int
    phase: str  # "calib" or "val"


def thirteen_point_layout(screen_w: int, screen_h: int) -> List[TargetPoint]:
    # 9-point grid + 4 inner points = 13
    norm = [
        (0.05, 0.05), (0.50, 0.05), (0.95, 0.05),
        (0.05, 0.50), (0.50, 0.50), (0.95, 0.50),
        (0.05, 0.95), (0.50, 0.95), (0.95, 0.95),
        (0.25, 0.25), (0.75, 0.25),
        (0.25, 0.75), (0.75, 0.75),
    ]
    pts: List[TargetPoint] = []
    for i, (nx, ny) in enumerate(norm, start=1):
        phase = "calib" if i <= 9 else "val"
        pts.append(TargetPoint(i, int(nx * screen_w), int(ny * screen_h), phase))
    return pts


def twenty_five_point_layout(screen_w: int, screen_h: int) -> List[TargetPoint]:
    """4×4 outer grid (calib) + 3×3 inner grid (val) = 25 points."""
    calib_pos = [0.05, 0.367, 0.633, 0.95]
    calib_norm = [(x, y) for y in calib_pos for x in calib_pos]  # 16 points

    val_pos = [0.25, 0.5, 0.75]
    val_norm = [(x, y) for y in val_pos for x in val_pos]        # 9 points

    pts: List[TargetPoint] = []
    for i, (nx, ny) in enumerate(calib_norm, start=1):
        pts.append(TargetPoint(i, int(nx * screen_w), int(ny * screen_h), "calib"))
    for i, (nx, ny) in enumerate(val_norm, start=len(calib_norm) + 1):
        pts.append(TargetPoint(i, int(nx * screen_w), int(ny * screen_h), "val"))
    return pts


def thirty_four_point_layout(screen_w: int, screen_h: int) -> List[TargetPoint]:
    """5×5 calib grid (25) + 3×3 val grid (9) = 34 points.

    Calib: [0.05, 0.28, 0.50, 0.72, 0.95] on both axes — denser coverage
    and enough data for degree=2 polynomial fitting with Ridge regularization.

    Val: [0.25, 0.50, 0.75] — strictly inside the calib convex hull,
    testing true interpolation accuracy.
    """
    calib_pos = [0.05, 0.28, 0.50, 0.72, 0.95]
    calib_norm = [(x, y) for y in calib_pos for x in calib_pos]  # 25 points

    val_pos = [0.25, 0.50, 0.75]
    val_norm = [(x, y) for y in val_pos for x in val_pos]        # 9 points

    pts: List[TargetPoint] = []
    for i, (nx, ny) in enumerate(calib_norm, start=1):
        pts.append(TargetPoint(i, int(nx * screen_w), int(ny * screen_h), "calib"))
    for i, (nx, ny) in enumerate(val_norm, start=len(calib_norm) + 1):
        pts.append(TargetPoint(i, int(nx * screen_w), int(ny * screen_h), "val"))
    return pts


def fifty_eight_point_layout(screen_w: int, screen_h: int) -> List[TargetPoint]:
    """7×7 calib grid (49) + 3×3 val grid (9) = 58 points.

    Calib positions: 7 evenly-spaced values on each axis (step 0.15):
      [0.05, 0.20, 0.35, 0.50, 0.65, 0.80, 0.95]

    With 49 calibration targets, degree=2 polynomial is identifiable for
    feature sets up to 11 features (91 terms × 0.6 ≈ 55 > 49 is the
    borderline; sets with ≤11 features have ≤78 terms → 49 ≥ 0.6 × 78 = 47).

    Session duration: ~4 min (vs ~2.5 min for thirty_four_point_layout).
    """
    calib_pos = [0.05, 0.20, 0.35, 0.50, 0.65, 0.80, 0.95]
    calib_norm = [(x, y) for y in calib_pos for x in calib_pos]  # 49 points

    val_pos = [0.25, 0.50, 0.75]
    val_norm = [(x, y) for y in val_pos for x in val_pos]        # 9 points

    pts: List[TargetPoint] = []
    for i, (nx, ny) in enumerate(calib_norm, start=1):
        pts.append(TargetPoint(i, int(nx * screen_w), int(ny * screen_h), "calib"))
    for i, (nx, ny) in enumerate(val_norm, start=len(calib_norm) + 1):
        pts.append(TargetPoint(i, int(nx * screen_w), int(ny * screen_h), "val"))
    return pts


def run_targets_task(
    targets_csv_path: Path,
    screen_w: int,
    screen_h: int,
    hold_s: float = 4.0,
    inter_s: float = 0.25,
    radius_px: int = 20,
    full_screen: bool = True,
    shuffle: bool = True,
    stabilization_s: float = 3.0,
    layout_fn=None,
) -> dict:
    """
    Shows calibration targets and writes targets.csv.

    hold_s=4.0 — long enough for natural head micro-movements while fixating,
    which teaches the model to be robust to head-position drift.

    shuffle=True — randomises order within each phase so the sequence is
    unpredictable and natural saccades are elicited.

    stabilization_s — blank + centre cross shown between the last calib target
    and the first val target; lets the user re-settle before validation.
    """
    if layout_fn is None:
        layout_fn = thirty_four_point_layout

    pygame.init()
    try:
        flags = pygame.FULLSCREEN if full_screen else 0
        screen = pygame.display.set_mode((0, 0), flags)
        real_w, real_h = screen.get_size()

        pygame.display.set_caption("Calibration targets")
        clock = pygame.time.Clock()

        bg = (255, 255, 255)
        dot_calib = (220, 0, 0)
        dot_val   = (0, 120, 220)
        col_text  = (0, 0, 0)
        col_cross = (120, 120, 120)

        all_points = layout_fn(real_w, real_h)

        calib_pts = [p for p in all_points if p.phase == "calib"]
        val_pts   = [p for p in all_points if p.phase == "val"]
        if shuffle:
            random.shuffle(calib_pts)
            random.shuffle(val_pts)
        points = calib_pts + val_pts

        with targets_csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["target_id", "phase", "t_start_s", "t_end_s",
                        "x_px", "y_px", "screen_w", "screen_h"])

            # Start screen
            font = pygame.font.SysFont(None, 48)
            msg = font.render("Look at the dot. Press SPACE to start.", True, col_text)
            screen.fill(bg)
            screen.blit(msg, msg.get_rect(center=(real_w // 2, real_h // 2)))
            pygame.display.flip()

            started = False
            while not started:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        raise RuntimeError("Closed.")
                    if event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_ESCAPE:
                            raise RuntimeError("Aborted.")
                        if event.key == pygame.K_SPACE:
                            started = True
                clock.tick(60)

            prev_phase: Optional[str] = None

            for p in points:
                # Pre-validation stabilization pause
                if p.phase == "val" and prev_phase == "calib" and stabilization_s > 0:
                    cx, cy = real_w // 2, real_h // 2
                    font_small = pygame.font.SysFont(None, 36)
                    stab_msg = font_small.render("Relax and centre...", True, col_cross)
                    t0_stab = time.perf_counter()
                    while (time.perf_counter() - t0_stab) < stabilization_s:
                        for event in pygame.event.get():
                            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                                raise RuntimeError("Aborted.")
                        screen.fill(bg)
                        pygame.draw.line(screen, col_cross, (cx - 24, cy), (cx + 24, cy), 2)
                        pygame.draw.line(screen, col_cross, (cx, cy - 24), (cx, cy + 24), 2)
                        screen.blit(stab_msg, stab_msg.get_rect(center=(cx, cy - 50)))
                        pygame.display.flip()
                        clock.tick(60)

                # Inter-target blank
                if inter_s > 0:
                    t0 = time.perf_counter()
                    while (time.perf_counter() - t0) < inter_s:
                        for event in pygame.event.get():
                            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                                raise RuntimeError("Aborted.")
                        screen.fill(bg)
                        pygame.display.flip()
                        clock.tick(120)

                # Show dot
                color = dot_val if p.phase == "val" else dot_calib
                t_start = time.perf_counter()
                while (time.perf_counter() - t_start) < hold_s:
                    for event in pygame.event.get():
                        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                            raise RuntimeError("Aborted.")
                    screen.fill(bg)
                    pygame.draw.circle(screen, color, (p.x_px, p.y_px), radius_px)
                    pygame.display.flip()
                    clock.tick(240)
                t_end = time.perf_counter()

                w.writerow([p.target_id, p.phase, f"{t_start:.6f}", f"{t_end:.6f}",
                            p.x_px, p.y_px, real_w, real_h])
                prev_phase = p.phase

        # End screen
        font = pygame.font.SysFont(None, 48)
        msg = font.render("Done. Press ESC to close.", True, col_text)
        screen.fill(bg)
        screen.blit(msg, msg.get_rect(center=(real_w // 2, real_h // 2)))
        pygame.display.flip()

        closed = False
        while not closed:
            for event in pygame.event.get():
                if event.type in (pygame.QUIT,):
                    closed = True
                if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    closed = True
            clock.tick(60)

        return {
            "screen_w": real_w,
            "screen_h": real_h,
            "n_targets": len(points),
            "n_calib": sum(1 for p in points if p.phase == "calib"),
            "n_val": sum(1 for p in points if p.phase == "val"),
            "hold_s": hold_s,
            "inter_s": inter_s,
            "radius_px": radius_px,
        }
    finally:
        pygame.quit()
