"""PaddleOCR wrapper (works with PaddleOCR 2.x and 3.x)."""
import cv2
import numpy as np


class PlateOCR:
    def __init__(self):
        import paddleocr
        major = int(str(getattr(paddleocr, "__version__", "2")).split(".")[0])
        self.v3 = major >= 3
        if self.v3:
            self.engine = paddleocr.PaddleOCR(
                lang="en", use_doc_orientation_classify=False,
                use_doc_unwarping=False, use_textline_orientation=False)
        else:
            self.engine = paddleocr.PaddleOCR(lang="en", use_angle_cls=False, show_log=False)

    @staticmethod
    def preprocess(img):
        h, w = img.shape[:2]
        target_h = 96
        if h != target_h:
            s = target_h / h
            img = cv2.resize(img, (max(1, int(w * s)), target_h),
                             interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(lab[:, :, 0])
        img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        return cv2.copyMakeBorder(img, 12, 12, 16, 16, cv2.BORDER_REPLICATE)

    def _raw_lines(self, img):
        """-> list of (poly Nx2, text, score)"""
        out = []
        if self.v3:
            for r in self.engine.predict(img):
                texts = r["rec_texts"]
                scores = r["rec_scores"]
                polys = r.get("rec_polys") if hasattr(r, "get") else None
                if polys is None:
                    polys = r["dt_polys"]
                for p, t, s in zip(polys, texts, scores):
                    out.append((np.asarray(p, float), t, float(s)))
        else:
            res = self.engine.ocr(img, cls=False)
            for page in res or []:
                for item in page or []:
                    poly, (t, s) = item
                    out.append((np.asarray(poly, float), t, float(s)))
        return out

    def read(self, crop_bgr):
        """Returns (text, confidence). Two-row plates are joined top->bottom."""
        img = self.preprocess(crop_bgr)
        items = []
        for poly, t, s in self._raw_lines(img):
            if not t.strip():
                continue
            x0, y0 = poly.min(0)
            x1, y1 = poly.max(0)
            items.append(dict(x=x0, cy=(y0 + y1) / 2, h=max(1.0, y1 - y0), t=t, s=s))
        if not items:
            return "", 0.0
        items.sort(key=lambda d: d["cy"])
        rows, row = [], [items[0]]
        for it in items[1:]:
            mean_h = sum(d["h"] for d in row) / len(row)
            if abs(it["cy"] - row[-1]["cy"]) < 0.6 * mean_h:
                row.append(it)
            else:
                rows.append(row)
                row = [it]
        rows.append(row)
        text, num, den = "", 0.0, 0
        for r in rows:
            for d in sorted(r, key=lambda d: d["x"]):
                text += d["t"]
                num += d["s"] * len(d["t"])
                den += len(d["t"])
        return text, (num / den if den else 0.0)
