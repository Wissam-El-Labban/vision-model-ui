/** Image extensions accepted even when the browser reports no MIME type for them —
 *  Chrome/Firefox on Linux and Windows often hand HEIC files over with `type: ""`. */
const IMAGE_EXTS = new Set(["heic", "heif", "webp", "avif", "png", "jpg", "jpeg", "gif", "bmp"]);

/** The `accept` value for image file pickers: `image/*` alone hides HEIC on
 *  systems that don't map the extension to a MIME type. */
export const IMAGE_ACCEPT = "image/*,.heic,.heif,.webp,.avif";

/** Whether a dropped/picked/pasted file should be treated as an image. */
export function isImageFile(f: File): boolean {
  if (f.type.startsWith("image/")) return true;
  const ext = f.name.split(".").pop()?.toLowerCase() ?? "";
  return !f.type && IMAGE_EXTS.has(ext);
}

function readDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result as string);
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

/** Whether this browser can actually decode the image (HEIC fails outside Safari). */
function canDisplay(dataUrl: string): Promise<boolean> {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => resolve(img.naturalWidth > 0);
    img.onerror = () => resolve(false);
    img.src = dataUrl;
  });
}

/** Read a File into a data-URL string (data:image/...;base64,...).
 *
 *  The original bytes are kept whenever the browser can show them. When it can't
 *  — HEIC/HEIF from an iPhone, mostly — the file goes to the backend once to be
 *  re-encoded as PNG, so everything downstream only ever sees a format it knows. */
export async function fileToDataUrl(file: File): Promise<string> {
  const url = await readDataUrl(file);
  if (await canDisplay(url)) return url;
  const form = new FormData();
  form.append("file", file);
  const res = await fetch("/api/images/convert", { method: "POST", body: form });
  if (!res.ok) {
    const detail = await res.json().then((j) => j.detail).catch(() => res.statusText);
    throw new Error(detail || `Couldn't read ${file.name}`);
  }
  return (await res.json()).data_url as string;
}

/** Normalize a data-URL image to a standard JPEG, downscaling so its longest
 *  side is <= maxDim. Always re-encodes via canvas (even when already small) so
 *  any browser-displayable source becomes a clean JPEG Ollama can decode — this
 *  avoids "Failed to load image" errors from unusual source encodings. Vision
 *  models also tokenize by resolution, so the downscale keeps context cheap.
 *
 *  This is lossy and irreversible, so it belongs on the path to a *consumer* that
 *  wants a small image — a vision model, or a thumbnail — and nowhere near what
 *  gets uploaded. It was once applied to every upload, which meant FLUX only ever
 *  saw a 1280px JPEG of a reference photo: two resamples and a lossy codec before
 *  the VAE, taking the fine detail that carries a face's identity with them. */
export function resizeDataUrl(dataUrl: string, maxDim = 1280): Promise<string> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const longest = Math.max(img.width, img.height);
      const scale = longest > maxDim ? maxDim / longest : 1;
      const canvas = document.createElement("canvas");
      canvas.width = Math.round(img.width * scale);
      canvas.height = Math.round(img.height * scale);
      const ctx = canvas.getContext("2d");
      if (!ctx) return reject(new Error("no canvas ctx"));
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      resolve(canvas.toDataURL("image/jpeg", 0.9));
    };
    img.onerror = reject;
    img.src = dataUrl;
  });
}

/** Rotate a data-URL image by `deg` (90 increments) via canvas. */
export function rotateDataUrl(dataUrl: string, deg: number): Promise<string> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const swap = deg % 180 !== 0;
      const canvas = document.createElement("canvas");
      canvas.width = swap ? img.height : img.width;
      canvas.height = swap ? img.width : img.height;
      const ctx = canvas.getContext("2d");
      if (!ctx) return reject(new Error("no canvas ctx"));
      ctx.translate(canvas.width / 2, canvas.height / 2);
      ctx.rotate((deg * Math.PI) / 180);
      ctx.drawImage(img, -img.width / 2, -img.height / 2);
      resolve(canvas.toDataURL("image/jpeg", 0.95));
    };
    img.onerror = reject;
    img.src = dataUrl;
  });
}

/** Mirror a data-URL image left-to-right via canvas. */
export function flipDataUrl(dataUrl: string): Promise<string> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const canvas = document.createElement("canvas");
      canvas.width = img.width;
      canvas.height = img.height;
      const ctx = canvas.getContext("2d");
      if (!ctx) return reject(new Error("no canvas ctx"));
      ctx.translate(canvas.width, 0);
      ctx.scale(-1, 1);
      ctx.drawImage(img, 0, 0);
      resolve(canvas.toDataURL("image/jpeg", 0.95));
    };
    img.onerror = reject;
    img.src = dataUrl;
  });
}
