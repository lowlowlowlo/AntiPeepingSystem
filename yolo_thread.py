import threading
import time
from collections import deque

import cv2
import numpy as np
from insightface.app import FaceAnalysis
from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from ultralytics import YOLO

from app_logger import log_event, log_exception


class YoloThread(QThread):
    frame_ready = Signal(QPixmap)
    alert_triggered = Signal(dict)
    status_changed = Signal(str)
    loading_changed = Signal(bool, str)

    def __init__(self, owner_feat, focal_length, face_real_width=0.16, cooldown_seconds=60, confirm_frames=50):
        super().__init__()
        self.owner_feat = owner_feat.astype(np.float32)
        self.focal_length = float(focal_length)
        self.face_real_width = float(face_real_width)
        self.cooldown_seconds = int(cooldown_seconds)
        self.confirm_frames = int(confirm_frames)

        self.running = True
        self.alert_active = False
        self.cooldown_until = 0.0
        self._in_cooldown = False
        self._clear_frames = 0
        self.clear_confirm_frames = max(3, self.confirm_frames // 3)

        self.owner_threshold = 0.78
        self.owner_cos_threshold = 0.35
        self.unlock_threshold = 0.78
        self.unlock_cos_threshold = 0.26
        self.stranger_threshold = 1.05
        self.yolo_conf_threshold = 0.70
        self.close_distance_threshold = 2.0
        self.person_height_threshold = 260

        self._history = deque(maxlen=max(6, self.confirm_frames))
        self._frame_lock = threading.Lock()
        self._latest_rgb = None
        self._last_status = "passerby"

        self.model = None
        self.arc = None
        self.cap = None

        log_event(
            "yolo_thread_initialized",
            cooldown_seconds=self.cooldown_seconds,
            confirm_frames=self.confirm_frames,
            focal_length=f"{self.focal_length:.2f}",
        )

    def _set_loading(self, is_loading: bool, message: str):
        self.loading_changed.emit(is_loading, message)
        log_event("monitor_loading_state", loading=is_loading, message=message or "ready")

    def _draw_person_overlays(self, qimg: QImage, boxes_xyxy, box_labels):
        painter = QPainter(qimg)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setFont(QFont("Microsoft YaHei", 12))

        for (x1, y1, x2, y2), (label_text, color) in zip(boxes_xyxy, box_labels):
            pen = QPen(color)
            pen.setWidth(3)
            painter.setPen(pen)
            painter.drawRoundedRect(x1, y1, max(1, x2 - x1), max(1, y2 - y1), 8, 8)

            metrics = painter.fontMetrics()
            text_w = metrics.horizontalAdvance(label_text) + 14
            text_h = metrics.height() + 8
            bg = QColor(color)
            bg.setAlpha(190)
            painter.fillRect(x1, max(0, y1 - text_h), text_w, text_h, bg)
            painter.setPen(QPen(QColor(255, 255, 255)))
            painter.drawText(x1 + 7, max(0, y1 - 6), label_text)

        painter.end()

    def get_latest_rgb_frame(self):
        with self._frame_lock:
            if self._latest_rgb is None:
                return None
            return self._latest_rgb.copy()

    def is_owner_face(self, embedding, strict=False):
        dist_feat = float(np.linalg.norm(self.owner_feat - embedding))
        cos_distance = float(1.0 - np.dot(self.owner_feat, embedding))
        if strict:
            matched = dist_feat <= self.unlock_threshold or cos_distance <= self.unlock_cos_threshold
        else:
            matched = dist_feat <= self.owner_threshold or cos_distance <= self.owner_cos_threshold
        return matched, dist_feat, cos_distance

    def is_facing_camera(self, face) -> bool:
        try:
            left_eye, right_eye = face.kps[0], face.kps[1]
            eye_diff = abs(left_eye[1] - right_eye[1])
            eye_dist = np.linalg.norm(left_eye - right_eye)
            return eye_dist > 0 and eye_diff < 0.1 * eye_dist
        except Exception:
            return False

    def estimate_distance(self, face) -> float:
        x1, _, x2, _ = face.bbox.astype(int)
        pixel_width = max(1, x2 - x1)
        return (self.face_real_width * self.focal_length) / float(pixel_width)

    def _emit_status(self, status: str):
        if status != self._last_status:
            self._last_status = status
            self.status_changed.emit(status)
            log_event("status_changed", status=status)

    def _record_frame_vote(self, frame_state: str):
        if frame_state != "cooldown":
            self._history.append(frame_state)
        owner_votes = sum(1 for item in self._history if item == "owner")
        voyeur_votes = sum(1 for item in self._history if item == "voyeur")

        if owner_votes >= max(3, self.confirm_frames // 2):
            return "owner"
        if voyeur_votes >= max(4, self.confirm_frames // 2 + 1):
            return "voyeur"
        if time.time() < self.cooldown_until:
            return "cooldown"
        return "passerby"

    def run(self):
        try:
            self._set_loading(True, "正在打开摄像头...")
            self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not self.cap.isOpened():
                log_event("camera_open_failed", camera_index=0)
                self.status_changed.emit("startup_failed")
                self._set_loading(True, "摄像头打开失败，请检查设备连接。")
                return

            self._set_loading(True, "正在加载 YOLO 模型...")
            self.model = YOLO("yolov8n.pt")

            self._set_loading(True, "正在加载人脸识别模型...")
            self.arc = FaceAnalysis(
                name="buffalo_l",
                providers=["CPUExecutionProvider"],
                allowed_modules=["detection", "recognition"],
            )
            self.arc.prepare(ctx_id=-1, det_size=(320, 320))
            self._set_loading(False, "")

            while self.running and self.cap.isOpened():
                ok, frame_bgr = self.cap.read()
                if not ok:
                    log_event("camera_read_failed")
                    break

                rgb_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                with self._frame_lock:
                    self._latest_rgb = rgb_full

                try:
                    results = self.model(frame_bgr, classes=[0], verbose=False)[0]
                except Exception as exc:
                    log_exception("yolo_infer_failed", exc)
                    results = None
                now = time.time()

                if self._in_cooldown and now >= self.cooldown_until:
                    self._in_cooldown = False
                    self._history.clear()
                    self._clear_frames = 0
                    log_event("alert_rearmed")

                faces = []
                owner_seen = False
                best_owner_dist = None
                best_owner_cos = None
                stranger_distance = None
                multiple_faces = False
                unknown_close = False
                face_infos = []

                try:
                    faces = self.arc.get(rgb_full)
                    multiple_faces = len(faces) > 1
                except Exception as exc:
                    log_exception("face_analysis_failed", exc)

                if now >= self.cooldown_until:
                    for face in faces:
                        emb = face.normed_embedding.astype(np.float32)
                        matched_owner, dist_feat, cos_distance = self.is_owner_face(emb)

                        if matched_owner:
                            owner_seen = True
                            if best_owner_dist is None or dist_feat < best_owner_dist:
                                best_owner_dist = dist_feat
                                best_owner_cos = cos_distance
                        distance_m = self.estimate_distance(face)
                        facing = self.is_facing_camera(face)
                        if facing and distance_m <= self.close_distance_threshold and dist_feat >= self.stranger_threshold:
                            stranger_distance = distance_m
                            unknown_close = True

                        x1f, y1f, x2f, y2f = face.bbox.astype(int).tolist()
                        face_infos.append(
                            {
                                "bbox": (x1f, y1f, x2f, y2f),
                                "center": ((x1f + x2f) // 2, (y1f + y2f) // 2),
                                "matched_owner": bool(matched_owner),
                                "distance_m": float(distance_m),
                                "facing": bool(facing),
                                "dist_feat": float(dist_feat),
                            }
                        )

                    confident_person_near = False
                    person_boxes = 0
                    if results is not None:
                        for box in results.boxes:
                            if int(box.cls[0]) != 0:
                                continue
                            conf = float(box.conf[0])
                            if conf < self.yolo_conf_threshold:
                                continue
                            person_boxes += 1
                            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                            if (y2 - y1) >= self.person_height_threshold:
                                confident_person_near = True

                    body_close_fallback = len(faces) == 0 and confident_person_near and person_boxes >= 1
                    stranger_scene = unknown_close or body_close_fallback

                    if stranger_scene:
                        frame_state = "voyeur"
                    elif owner_seen:
                        frame_state = "owner"
                    else:
                        frame_state = "passerby"
                else:
                    frame_state = "cooldown"

                if frame_state == "voyeur":
                    self._clear_frames = 0
                elif frame_state != "cooldown":
                    self._clear_frames += 1

                if self._clear_frames >= self.clear_confirm_frames and self.alert_active:
                    self.alert_active = False
                    self._history.clear()
                    log_event("alert_ready_after_scene_clear", clear_frames=self._clear_frames)

                stable_state = self._record_frame_vote(frame_state)
                self._emit_status(stable_state)

                if stable_state == "voyeur" and not self.alert_active:
                    self.alert_active = True
                    payload = {
                        "best_owner_dist": f"{best_owner_dist:.3f}" if best_owner_dist is not None else "N/A",
                        "best_owner_cos_distance": f"{best_owner_cos:.3f}" if best_owner_cos is not None else "N/A",
                        "stranger_distance_m": f"{stranger_distance:.2f}" if stranger_distance is not None else "N/A",
                        "faces_detected": len(faces),
                        "multiple_faces": multiple_faces,
                    }
                    log_event("alert_triggered", **payload)
                    self.alert_triggered.emit(payload)

                h, w, ch = rgb_full.shape
                qimg = QImage(rgb_full.data, w, h, ch * w, QImage.Format_RGB888).copy()

                boxes_xyxy = []
                box_labels = []
                if results is not None:
                    for box in results.boxes:
                        if int(box.cls[0]) != 0:
                            continue
                        conf = float(box.conf[0])
                        if conf < self.yolo_conf_threshold:
                            continue

                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        boxes_xyxy.append((x1, y1, x2, y2))

                        matched_face = None
                        for info in face_infos:
                            cx, cy = info["center"]
                            if x1 <= cx <= x2 and y1 <= cy <= y2:
                                matched_face = info
                                break

                        role = "路人"
                        color = QColor(72, 193, 104)
                        dist_text = ""

                        if matched_face is not None:
                            dist_text = f"  d≈{matched_face['distance_m']:.2f}m"
                            if matched_face["matched_owner"]:
                                role = "主人"
                                color = QColor(70, 160, 255)
                            elif (
                                matched_face["facing"]
                                and matched_face["distance_m"] <= self.close_distance_threshold
                                and matched_face["dist_feat"] >= self.stranger_threshold
                            ):
                                role = "旁观者"
                                color = QColor(232, 68, 68)
                        elif stable_state == "voyeur" and len(faces) == 0:
                            role = "旁观者"
                            color = QColor(232, 68, 68)

                        box_labels.append((f"{role}{dist_text}", color))

                if boxes_xyxy:
                    self._draw_person_overlays(qimg, boxes_xyxy, box_labels)

                self.frame_ready.emit(QPixmap.fromImage(qimg, Qt.NoFormatConversion))
        except Exception as exc:
            log_exception("yolo_thread_run_failed", exc)
        finally:
            try:
                if self.cap is not None:
                    self.cap.release()
            except Exception as exc:
                log_exception("camera_release_failed", exc)

    def reset_cooldown(self):
        self.cooldown_until = time.time() + self.cooldown_seconds
        self._in_cooldown = True
        self.alert_active = False
        self._history.clear()
        self._clear_frames = 0
        self._emit_status("cooldown")
        log_event("alert_cleared", cooldown_until=f"{self.cooldown_until:.2f}")

    def stop(self):
        self.running = False
        log_event("yolo_thread_stop_requested")
