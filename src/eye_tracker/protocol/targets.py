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
        pts.append(TargetPoint(i, int(nx * screen_w), int(ny * screen_h)))
    return pts


def run_targets_task(
    targets_csv_path: Path,
    screen_w: int,
    screen_h: int,
    hold_s: float = 1.2,
    inter_s: float = 0.25,
    radius_px: int = 10,
    full_screen: bool = True,
) -> dict:
    """
    Shows 13 targets and writes targets.csv with perf_counter timestamps:
      target_id, t_start_s, t_end_s, x_px, y_px, screen_w, screen_h
    """
    pygame.init()
    try:
        flags = pygame.FULLSCREEN if full_screen else 0

        # IMPORTANT: (0,0) lets pygame pick the real fullscreen size (handles DPI scaling)
        screen = pygame.display.set_mode((0, 0), flags)
        real_w, real_h = screen.get_size()

        pygame.display.set_caption("Calibration targets (13-point)")
        clock = pygame.time.Clock()

        bg = (255, 255, 255)
        dot = (220, 0, 0)
        text = (0, 0, 0)

        points = thirteen_point_layout(real_w, real_h)

        with targets_csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            # Correct CSV header:
            w.writerow(["target_id", "t_start_s", "t_end_s", "x_px", "y_px", "screen_w", "screen_h"])

            # Start message (centered using the REAL size)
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
                    pygame.draw.circle(screen, dot, (p.x_px, p.y_px), radius_px)
                    pygame.display.flip()
                    clock.tick(240)

                t_end = time.perf_counter()
                # Save REAL screen size used for rendering (not the requested 2560x1600)
                w.writerow([p.target_id, f"{t_start:.6f}", f"{t_end:.6f}", p.x_px, p.y_px, real_w, real_h])

        # End screen (centered)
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
            # Return both the requested and the real size (useful for logs/metadata)
            "requested_screen_w": screen_w,
            "requested_screen_h": screen_h,
            "screen_w": real_w,
            "screen_h": real_h,
            "n_targets": len(points),
            "hold_s": hold_s,
            "inter_s": inter_s,
            "radius_px": radius_px,
        }
    finally:
        pygame.quit()