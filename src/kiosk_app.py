import os
import sys
import csv
import json
import time
import argparse
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import joblib
import onnxruntime as ort
from cryptography.fernet import Fernet
from skimage.feature import local_binary_pattern

ARC_REF_5PTS = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041]
], dtype=np.float32)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def crop_bbox_padded(img_bgr, box, scale=1.2, out_size=128):
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    side = max((x2 - x1) * scale, (y2 - y1) * scale, 32.0)
    nx1, ny1 = max(0, int(cx - side / 2.0)), max(0, int(cy - side / 2.0))
    nx2, ny2 = min(w, int(cx + side / 2.0)), min(h, int(cy + side / 2.0))
    if nx2 <= nx1 or ny2 <= ny1:
        return cv2.resize(img_bgr, (out_size, out_size))
    return cv2.resize(img_bgr[ny1:ny2, nx1:nx2], (out_size, out_size))


def align_face_5pt(img_bgr, kps_5pt, out_size=112):
    src = np.array(kps_5pt, dtype=np.float32).reshape(5, 2)
    dst = ARC_REF_5PTS * (out_size / 112.0)
    M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if M is None:
        return cv2.resize(img_bgr, (out_size, out_size))
    return cv2.warpAffine(img_bgr, M, (out_size, out_size), flags=cv2.INTER_LINEAR)


def extract_hsv_ycbcr_lbp_features(crop_bgr, P=8, R=1):
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    ycbcr = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2YCrCb)
    chans = [hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2], ycbcr[:, :, 0], ycbcr[:, :, 2], ycbcr[:, :, 1]]
    n_bins = P + 2
    feats = []
    for ch in chans:
        lbp = local_binary_pattern(ch, P=P, R=R, method='uniform')
        hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
        feats.append(hist.astype(np.float32))
    return np.concatenate(feats, axis=0)


def compute_fft_highfreq_score(crop_bgr, radius_ratio=0.25):
    gray = cv2.resize(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), (128, 128))
    f_shift = np.fft.fftshift(np.fft.fft2(gray))
    power = (np.abs(f_shift) + 1e-8) ** 2
    h, w = power.shape
    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    high_e = float(np.sum(power[dist >= radius_ratio * min(cx, cy)]))
    tot_e = float(np.sum(power)) + 1e-12
    return float(np.clip(high_e / tot_e, 0.0, 1.0))


class EncryptedDB:
    def __init__(self, enc_path: Path, key_path: Path):
        self.enc_path = enc_path
        self.key_path = key_path
        if self.key_path.exists():
            self.key = self.key_path.read_bytes().strip()
        else:
            self.key = Fernet.generate_key()
            self.key_path.write_bytes(self.key)
        self.cipher = Fernet(self.key)
        self.data = self._load()

    def _load(self):
        if not self.enc_path.exists():
            return {}
        raw = self.cipher.decrypt(self.enc_path.read_bytes())
        obj = json.loads(raw.decode('utf-8'))
        return {k: np.array(v, dtype=np.float32) for k, v in obj.items()}

    def _save(self):
        serializable = {k: v.tolist() for k, v in self.data.items()}
        enc = self.cipher.encrypt(json.dumps(serializable).encode('utf-8'))
        self.enc_path.write_bytes(enc)

    def enroll(self, user_id: str, emb: np.ndarray):
        self.data[user_id] = emb.astype(np.float32)
        self._save()

    def delete_user(self, user_id: str) -> bool:
        if user_id in self.data:
            del self.data[user_id]
            self._save()
            return True
        return False

    def match(self, emb: np.ndarray, threshold: float):
        if not self.data or emb is None:
            return 'UNKNOWN', -1.0
        best_id, best_sim = 'UNKNOWN', -1.0
        for uid, ref in self.data.items():
            sim = float(np.dot(emb, ref) / ((np.linalg.norm(emb) * np.linalg.norm(ref)) + 1e-12))
            if sim > best_sim:
                best_sim = sim
                best_id = uid
        if best_sim >= threshold:
            return best_id, best_sim
        return 'UNKNOWN', best_sim


class KioskPipeline:
    def __init__(self, models_dir: Path):
        self.models_dir = models_dir
        self.cfg = json.loads((models_dir / 'config.json').read_text(encoding='utf-8'))
        self.yunet = cv2.FaceDetectorYN.create(
            str(models_dir / 'face_detection_yunet_2023mar.onnx'),
            '', (320, 320), 0.6, 0.3, 5000
        )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, os.cpu_count() or 4)
        self.liveness_sess = ort.InferenceSession(
            str(models_dir / 'liveness_cnn.onnx'), sess_options=opts, providers=['CPUExecutionProvider']
        )
        self.rec_sess = ort.InferenceSession(
            str(models_dir / 'w600k_r50.onnx'), sess_options=opts, providers=['CPUExecutionProvider']
        )
        self.scaler = joblib.load(models_dir / 'scaler.joblib')
        self.lbp_svm = joblib.load(models_dir / 'lbp_svm.joblib')
        self.fusion_clf = joblib.load(models_dir / 'fusion_logreg.joblib')

    def detect_face(self, img_bgr):
        h, w = img_bgr.shape[:2]
        self.yunet.setInputSize((w, h))
        _, faces = self.yunet.detect(img_bgr)
        if faces is None or len(faces) == 0:
            return None
        cx, cy = w / 2.0, h / 2.0
        best = min(faces, key=lambda f: ((f[0] + f[2] / 2.0) - cx) ** 2 + ((f[1] + f[3] / 2.0) - cy) ** 2)
        x, y, bw, bh = float(best[0]), float(best[1]), float(best[2]), float(best[3])
        bbox = [x, y, x + bw, y + bh]
        kps_5pt = np.array([
            [best[4], best[5]],
            [best[6], best[7]],
            [best[8], best[9]],
            [best[10], best[11]],
            [best[12], best[13]],
        ], dtype=np.float32)
        return bbox, kps_5pt

    def predict_liveness(self, img_bgr, bbox):
        sc_cnn = float(self.cfg.get('crop_scale_cnn', 1.4))
        sc_svm = float(self.cfg.get('crop_scale_svm', 1.2))
        fft_r = float(self.cfg.get('fft_radius_ratio', 0.25))

        crop_cnn = crop_bbox_padded(img_bgr, bbox, scale=sc_cnn, out_size=224)
        crop_svm = crop_bbox_padded(img_bgr, bbox, scale=sc_svm, out_size=128)

        rgb = cv2.cvtColor(crop_cnn, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = np.transpose((rgb - IMAGENET_MEAN) / IMAGENET_STD, (2, 0, 1))[None, ...].astype(np.float32)
        in_name = self.liveness_sess.get_inputs()[0].name
        logits = self.liveness_sess.run(None, {in_name: inp})[0][0]
        exp_l = np.exp(logits - np.max(logits))
        p_cnn = float((exp_l / np.sum(exp_l))[1])

        f_lbp = extract_hsv_ycbcr_lbp_features(crop_svm).reshape(1, -1)
        p_svm = float(self.lbp_svm.predict_proba(self.scaler.transform(f_lbp))[0, 1])
        p_fft = compute_fft_highfreq_score(crop_svm, radius_ratio=fft_r)

        X_fus = np.array([[p_cnn, p_svm, p_fft]], dtype=np.float32)
        fused_score = float(self.fusion_clf.predict_proba(X_fus)[0, 1])
        th = float(self.cfg.get('liveness_threshold', 0.5))
        is_live = fused_score >= th
        return is_live, fused_score, {'cnn': p_cnn, 'svm': p_svm, 'fft': p_fft}

    def extract_embedding(self, img_bgr, kps_5pt):
        aligned = align_face_5pt(img_bgr, kps_5pt, out_size=112)
        rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB).astype(np.float32)
        blob = ((rgb - 127.5) / 128.0).transpose(2, 0, 1)[None, ...].astype(np.float32)
        in_name = self.rec_sess.get_inputs()[0].name
        emb = self.rec_sess.run(None, {in_name: blob})[0].flatten().astype(np.float32)
        norm = np.linalg.norm(emb) + 1e-12
        return emb / norm


def log_attendance(csv_path: Path, user_id: str, live_score: float, match_score: float, status: str):
    write_header = not csv_path.exists()
    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(['user_id', 'timestamp', 'liveness_score', 'match_score', 'status'])
        ts = datetime.now(timezone.utc).isoformat()
        writer.writerow([user_id, ts, round(live_score, 4), round(match_score, 4), status])


def process_frame(frame_bgr, pipe: KioskPipeline, db: EncryptedDB, att_path: Path, do_log=True):
    res_w, res_h = pipe.cfg.get('kiosk_resolution', [640, 480])
    frame = cv2.resize(frame_bgr, (int(res_w), int(res_h)))
    det = pipe.detect_face(frame)
    if det is None:
        return frame, {'status': 'NO_FACE', 'user_id': 'NONE', 'live_score': 0.0, 'match_score': -1.0}

    bbox, kps = det
    is_live, live_score, cues = pipe.predict_liveness(frame, bbox)
    x1, y1, x2, y2 = [int(v) for v in bbox]

    if not is_live:
        status = 'SPOOF_REJECTED'
        if do_log:
            log_attendance(att_path, 'UNKNOWN', live_score, -1.0, status)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(frame, f'SPOOF ({live_score:.2f})', (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        return frame, {'status': status, 'user_id': 'UNKNOWN', 'live_score': live_score, 'match_score': -1.0}

    emb = pipe.extract_embedding(frame, kps)
    match_th = float(pipe.cfg.get('face_cosine_threshold', 0.35))
    uid, sim = db.match(emb, match_th)
    status = 'VERIFIED' if uid != 'UNKNOWN' else 'UNKNOWN_PERSON'
    if do_log:
        log_attendance(att_path, uid, live_score, sim, status)

    color = (0, 200, 0) if status == 'VERIFIED' else (0, 165, 255)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, f'{uid} | live={live_score:.2f} | sim={sim:.2f}', (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return frame, {'status': status, 'user_id': uid, 'live_score': live_score, 'match_score': sim}


def main():
    parser = argparse.ArgumentParser(description='Project 4 Kiosk: Face Verification + Liveness')
    parser.add_argument('--models-dir', type=str, default='exported_models')
    parser.add_argument('--enroll', action='store_true', help='Enroll a subject from an image')
    parser.add_argument('--name', type=str, default='', help='Subject/User ID for enrollment or deletion')
    parser.add_argument('--image', type=str, default='', help='Path to test/enrollment image')
    parser.add_argument('--webcam', action='store_true', help='Run real-time webcam kiosk loop')
    parser.add_argument('--delete-user', type=str, default='', help='Delete enrolled data ("delete my data")')
    parser.add_argument('--command', type=str, default='', help='Text command, e.g. "delete my data <id>"')
    args = parser.parse_args()

    base = Path('.')
    db = EncryptedDB(base / 'enrolled_db.enc', base / 'secret.key')
    att_path = base / 'attendance.csv'

    if args.delete_user:
        ok = db.delete_user(args.delete_user)
        print(f'Deleted user "{args.delete_user}": {ok}')
        return

    if args.command.strip().lower().startswith('delete my data'):
        parts = args.command.strip().split()
        target_id = parts[-1] if len(parts) > 3 else args.name
        if not target_id:
            print('Specify user ID: --command "delete my data <user_id>"')
            return
        ok = db.delete_user(target_id)
        print(f'Privacy command executed -> deleted "{target_id}": {ok}')
        return

    pipe = KioskPipeline(Path(args.models_dir))

    if args.enroll:
        if not args.name or not args.image:
            print('Use: --enroll --name <user_id> --image <path>')
            sys.exit(1)
        img = cv2.imread(args.image)
        if img is None:
            print(f'Cannot read image: {args.image}')
            sys.exit(1)
        det = pipe.detect_face(img)
        if det is None:
            print('No face detected in enrollment image.')
            sys.exit(1)
        _, kps = det
        emb = pipe.extract_embedding(img, kps)
        db.enroll(args.name, emb)
        print(f'Enrolled "{args.name}" into encrypted store ({db.enc_path}). Raw image NOT saved.')
        return

    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            print(f'Cannot read image: {args.image}')
            sys.exit(1)
        t0 = time.perf_counter()
        out_frame, info = process_frame(img, pipe, db, att_path, do_log=True)
        dt = max(1e-6, time.perf_counter() - t0)
        print(f'Result: {info} | Latency: {dt*1000:.1f} ms ({1.0/dt:.2f} FPS)')
        out_path = base / 'test_samples' / 'last_prediction.jpg'
        cv2.imwrite(str(out_path), out_frame)
        return

    if args.webcam or not args.image:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print('Webcam not available. Use --image <path> to test on an image.')
            return
        res_w, res_h = pipe.cfg.get('kiosk_resolution', [640, 480])
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(res_w))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(res_h))
        print('Press "q" to quit.')
        n_frames = 0
        t_start = time.perf_counter()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            out_frame, _ = process_frame(frame, pipe, db, att_path, do_log=True)
            n_frames += 1
            elapsed = max(1e-6, time.perf_counter() - t_start)
            fps = n_frames / elapsed
            cv2.putText(out_frame, f'CPU FPS: {fps:.1f}', (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.imshow('Kiosk Verification + Liveness', out_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()
        total_t = max(1e-6, time.perf_counter() - t_start)
        print(f'Processed {n_frames} frames in {total_t:.2f}s -> Avg CPU FPS: {n_frames/total_t:.2f}')


if __name__ == '__main__':
    main()
