from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List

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
    """4×4 outer grid (calib) + 3×3 inner grid (val) = 25 points.

    Calib points cover the full screen at [0.05, 0.367, 0.633, 0.95].
    Val points fill the interior at [0.25, 0.5, 0.75] — all inside the
    calib grid, so validation measures true interpolation error.
    """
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


def run_targets_task(
    targets_csv_path: Path,
    screen_w: int,
    screen_h: int,
    hold_s: float = 1.2,
    inter_s: float = 0.25,
    radius_px: int = 20,
    full_screen: bool = True,
) -> dict:
    """
    Shows 25 targets (16 calib + 9 val) and writes targets.csv with perf_counter timestamps:
    target_id, phase, t_start_s, t_end_s, x_px, y_px, screen_w, screen_h
    """
    pygame.init()
    try:
        flags = pygame.FULLSCREEN if full_screen else 0
        screen = pygame.display.set_mode((0, 0), flags)  # (0,0) => real fullscreen (DPI-safe)
        real_w, real_h = screen.get_size()

        pygame.display.set_caption("Calibration targets (25-point)")
        clock = pygame.time.Clock()

        bg = (255, 255, 255)  # white
        dot = (220, 0, 0)     # red
        dot_val = (0, 120, 220)  # blue for validation points
        text = (0, 0, 0)      # black

        points = twenty_five_point_layout(real_w, real_h)

        with targets_csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["target_id", "phase", "t_start_s", "t_end_s", "x_px", "y_px", "screen_w", "screen_h"])

            # Start message
            font = pygame.font.SysFont(None, 48)
            msg = font.render("Look at the dot. Press SPACE to start.", True, text)
            screen.fill(bg)
            msg_rect = msg.get_rect(center=(real_w // 2, real_h // 2))
            screen.blit(msg, msg_rect)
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

            # Run targets
            for p in points:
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

                # Show dot and log interval
                t_start = time.perf_counter()
                while (time.perf_counter() - t_start) < hold_s:
                    for event in pygame.event.get():
                        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                            raise RuntimeError("Aborted.")
                    screen.fill(bg)
                    color = dot_val if p.phase == "val" else dot
                    pygame.draw.circle(screen, color, (p.x_px, p.y_px), radius_px)
                    pygame.display.flip()
                    clock.tick(240)
                t_end = time.perf_counter()

                w.writerow([p.target_id, p.phase, f"{t_start:.6f}", f"{t_end:.6f}", p.x_px, p.y_px, real_w, real_h])

        # End screen
        font = pygame.font.SysFont(None, 48)
        msg = font.render("Done. Press ESC to close.", True, text)
        screen.fill(bg)
        msg_rect = msg.get_rect(center=(real_w // 2, real_h // 2))
        screen.blit(msg, msg_rect)
        pygame.display.flip()

        closed = False
        while not closed:
            for event in pygame.event.get():
                if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    closed = True
                if event.type == pygame.QUIT:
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