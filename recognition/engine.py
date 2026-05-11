import cv2
import numpy as np
from insightface.app import FaceAnalysis
from config import FACE_MODEL_NAME, FACE_SIMILARITY_THRESHOLD

class RecognitionEngine:
    def __init__(self):
        self.face_app = FaceAnalysis(name=FACE_MODEL_NAME)
        # ctx_id = -1 to force CPU, use 0 for GPU
        self.face_app.prepare(ctx_id=-1, det_size=(480,480))
        self.embeddings_map = {} # {user_id: [embedding1, ...]}
        self.identity_map = {} # {user_id: full_name}
        print(f"[INFO] Recognition Engine initialized with model: {FACE_MODEL_NAME}")

    def update_embeddings(self, new_embeddings):
        """Update the local cache of face embeddings."""
        if not isinstance(new_embeddings, dict):
            print(f"[WARNING] Expected dict for embeddings, got {type(new_embeddings)}")
            return

        embeddings_map = {}
        identity_map = {}
        for user_id, payload in new_embeddings.items():
            if isinstance(payload, dict):
                vectors = payload.get("embeddings", [])
                identity_map[user_id] = payload.get("full_name") or user_id
            elif isinstance(payload, list):
                vectors = payload
                identity_map[user_id] = user_id
            else:
                print(f"[DEBUG] Skipping invalid payload for {user_id}: {type(payload)}")
                continue

            parsed_vectors = []
            if not isinstance(vectors, list):
                print(f"[DEBUG] Skipping non-list vectors for {user_id}")
                continue

            for vector in vectors:
                try:
                    # Explicitly check if vector is a sequence (list/array)
                    if not isinstance(vector, (list, np.ndarray, tuple)):
                        continue
                    arr = np.asarray(vector, dtype=np.float32)
                except (TypeError, ValueError):
                    continue
                if arr.ndim == 1 and arr.size:
                    parsed_vectors.append(arr)

            if parsed_vectors:
                embeddings_map[user_id] = parsed_vectors
            else:
                print(f"[DEBUG] No valid vectors found for {user_id}")

        self.embeddings_map = embeddings_map
        self.identity_map = identity_map
        print(f"[INFO] Updated embeddings for {len(self.embeddings_map)} users")

    def detect_faces(self, frame, target_w=480):
        """Detect faces on a resized frame and return original-scale boxes."""
        h, w = frame.shape[:2]
        target_w = min(target_w, w)
        scale = target_w / max(w, 1)
        target_h = int(h * scale)
        small = cv2.resize(frame, (target_w, target_h))
        
        detected_faces = self.face_app.get(small)
        results = []

        for f in detected_faces:
            bbox = (f.bbox * (1/scale)).astype(int).tolist()
            results.append({
                "bbox": bbox,
                "embedding": f.embedding,
                "det_score": float(getattr(f, "det_score", 0.0) or 0.0),
            })
        return results

    def detect_and_recognize(self, frame):
        """Detect faces and try to recognize them. Returns only recognized identities."""
        results = []
        for face in self.detect_faces(frame, target_w=640):
            user_id, full_name, score = self.recognize_embedding(face["embedding"])
            
            # Filter: Only include recognized faces
            if user_id:
                results.append({
                    "user_id": user_id,
                    "full_name": full_name,
                    "confidence": float(score),
                    "bbox": face["bbox"],
                    "embedding": face["embedding"].tolist()
                })
        return results

    def recognize_embedding(self, embedding):
        user_id, score = self._recognize(embedding)
        return user_id, self.identity_map.get(user_id, user_id), score

    def _recognize(self, embedding):
        """Match embedding against the local map."""
        best_user = None
        best_score = FACE_SIMILARITY_THRESHOLD

        emb = np.array(embedding, dtype=np.float32)
        norm_emb = np.linalg.norm(emb)
        if norm_emb == 0:
            return None, 0.0

        for user_id, user_embeddings in self.embeddings_map.items():
            for db_emb in user_embeddings:
                norm_db = np.linalg.norm(db_emb)
                if norm_db == 0:
                    continue
                
                # Cosine Similarity
                sim = float(np.dot(emb, db_emb) / (norm_emb * norm_db))
                if sim > best_score:
                    best_score = sim
                    best_user = user_id

        return best_user, best_score

    def analyze_liveness(self, frame, expected_challenge):
        """
        Analyze a frame for a specific challenge.
        Returns: (is_passed, message, embedding, quality_score)
        """
        faces = self.face_app.get(frame)
        if len(faces) == 0:
            return False, "Wajah tidak terdeteksi", None, 0.0
        if len(faces) > 1:
            return False, "Terdeteksi lebih dari 1 wajah", None, 0.0
            
        face = faces[0]
        quality_score = float(getattr(face, "det_score", 0.0) or 0.0)
        
        # Validasi Threshold Kualitas
        if quality_score < 0.7: # Hardcoded for now or use config
            return False, f"Kualitas wajah kurang baik ({quality_score:.2f}). Cari pencahayaan lebih terang.", None, quality_score
        
        # KPS (5 points): 0: left eye, 1: right eye, 2: nose, 3: left mouth, 4: right mouth
        kps = face.kps
        left_eye = kps[0]
        right_eye = kps[1]
        nose = kps[2]
        left_mouth = kps[3]
        right_mouth = kps[4]
        
        dist_nose_left = abs(nose[0] - left_eye[0])
        dist_nose_right = abs(right_eye[0] - nose[0])
        
        if expected_challenge == "left":
            if dist_nose_left < dist_nose_right * 0.6:
                return True, "Berhasil menoleh ke kiri", face.embedding.tolist(), quality_score
            return False, "Tolong menoleh ke kiri", None, quality_score
            
        elif expected_challenge == "right":
            if dist_nose_right < dist_nose_left * 0.6:
                return True, "Berhasil menoleh ke kanan", face.embedding.tolist(), quality_score
            return False, "Tolong menoleh ke kanan", None, quality_score
            
        elif expected_challenge == "smile":
            eye_dist = np.linalg.norm(left_eye - right_eye)
            mouth_width = np.linalg.norm(left_mouth - right_mouth)
            if mouth_width > eye_dist * 0.85:
                return True, "Berhasil senyum", face.embedding.tolist(), quality_score
            return False, "Silakan tersenyum lebar", None, quality_score

        elif expected_challenge == "center":
            h, w = frame.shape[:2]
            center_x, center_y = w // 2, h // 2
            face_center_x = (face.bbox[0] + face.bbox[2]) / 2
            face_center_y = (face.bbox[1] + face.bbox[3]) / 2
            
            if abs(face_center_x - center_x) > w * 0.15 or abs(face_center_y - center_y) > h * 0.15:
                return False, "Posisikan wajah di tengah siluet", None, quality_score

            ratio = dist_nose_left / (dist_nose_right + 1e-5)
            if 0.7 < ratio < 1.3:
                return True, "Posisi wajah sesuai", face.embedding.tolist(), quality_score
            return False, "Hadap depan dengan lurus", None, quality_score
            
        return False, "Tantangan tidak dikenal", None, 0.0
