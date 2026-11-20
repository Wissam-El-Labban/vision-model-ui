import type { FluxModel, FluxRole, GenMode } from "./api";
import type { AgentToolId, GenOp } from "./types";

/** Which set of transformers a workflow draws from. A FLUX.2 model serves both
 *  image roles; on FLUX.1 the sets are disjoint (dev creates, Kontext edits).
 *  `animate` is disjoint from all of them — only a video model can serve it. */
export function roleFor(op: GenOp): FluxRole {
  if (op === "animate") return "animate";
  // `control` is an edit-role op: it conditions on ReferenceLatent, which is what
  // that role means, even though what comes out is a new image. Mirrors the
  // backend's `role_for_mode`.
  return op === "create" ? "create" : "edit";
}

/** The workflow each agent tool runs, for picking the model it will load. Mirrors
 *  the backend's tool → mode mapping in agent.py. */
const AGENT_TOOL_OP: Record<AgentToolId, GenOp> = {
  create_image: "create",
  edit_image: "edit",
  combine_images: "compose",
  control_image: "control",
  animate_image: "animate",
};

/** The image/video models an agent turn could run on, given its switched-on
 *  tools: one entry per distinct model, each with an op that resolves to it.
 *  Image tools come first and video last; on FLUX.2 every image tool shares one
 *  model, so that's usually one image entry, and FLUX.1's dev + Kontext split
 *  shows as two. `imagePick` and `videoPick` are the agent's ⚙️ picks, kept
 *  apart for the same reason the backend's `_agent_pick` keeps them apart. */
export function agentModels(
  tools: AgentToolId[],
  imagePick: string,
  videoPick: string,
  models: FluxModel[]
): { op: GenOp; name: string }[] {
  const out: { op: GenOp; name: string }[] = [];
  for (const op of ["create", "edit", "compose", "control", "animate"] as GenOp[]) {
    if (!tools.some((t) => AGENT_TOOL_OP[t] === op)) continue;
    const picked = op === "animate" ? videoPick : imagePick;
    const name = resolveFlux(picked, models, roleFor(op));
    if (name && !out.some((m) => m.name === name)) out.push({ op, name });
  }
  return out;
}

/** The backend mode a composer workflow submits as.
 *
 * `create` is the only op that isn't a mode of its own: it splits on whether a
 * source image is attached. Callers must agree on this — the prompt enhancer is
 * briefed per mode, and an edit briefed as a create gets a scene description
 * where it needed an instruction. */
export function modeFor(op: GenOp, images: string[]): GenMode {
  if (op === "animate") return "animate";
  if (op === "edit") return "edit";
  if (op === "compose") return "compose";
  if (op === "control") return "control";
  return images.length ? "img2img" : "txt2img";
}

/** The images a workflow conditions on, given everything attached. compose fuses
 *  all of them; edit changes the first and draws subjects from the rest; create
 *  takes a single source (or none, for txt2img); animate takes exactly one — Wan
 *  I2V has a single start frame, and a second attachment would be dropped
 *  silently rather than used. control reads the first as the structure source and
 *  the rest as subject references, the same split edit uses. */
export function imagesFor(op: GenOp, images: string[]): string[] {
  return op === "create" || op === "animate" ? images.slice(0, 1) : images;
}

/** The model a mode will actually run on.
 *
 * This is the *only* place that answers that question. It used to be answered
 * twice — once in the composer to decide what to show, once in the backend to
 * decide what to load — off two different orderings, so the UI could display
 * klein while dev did the work. Display and dispatch both call this now, so the
 * two cannot disagree; `list_unets` is sorted in catalog order to match the
 * backend's `_default_for` besides.
 *
 * "" means "no explicit pick", which resolves to the first model that can serve
 * the role. A pick that can't serve the role resolves the same way, mirroring
 * the backend's `_resolve_unet`.
 */
export function resolveFlux(picked: string, models: FluxModel[], role: FluxRole): string {
  const forRole = models.filter((m) => m.roles.includes(role));
  return forRole.find((m) => m.name === picked)?.name ?? forRole[0]?.name ?? "";
}

/** Qwen's per-checkpoint defaults, mirroring the backend's `_QWEN_STEPS_BY_UNET`
 *  and `_QWEN_CFG_BY_UNET` (flux_client.py). Within this one family the published
 *  settings vary more than the families do from each other — the create halves
 *  run long at cfg 4, the edit halves shorter and lower — so they are a table
 *  rather than a family-wide constant. Keyed by weight *file* rather than bundle,
 *  because one Qwen bundle ships both halves and they disagree. Anything unlisted
 *  falls back to the create defaults, the same way the backend does. */
const QWEN_STEPS: Record<string, number> = {
  "qwen_image_2512_fp8_e4m3fn.safetensors": 50,
  "qwen_image_fp8_e4m3fn.safetensors": 20,
  "qwen_image_edit_2511_fp8mixed.safetensors": 40,
  "qwen_image_edit_fp8_e4m3fn.safetensors": 20,
};
const QWEN_CFG: Record<string, number> = {
  "qwen_image_2512_fp8_e4m3fn.safetensors": 4,
  "qwen_image_fp8_e4m3fn.safetensors": 4,
  "qwen_image_edit_2511_fp8mixed.safetensors": 3,
  "qwen_image_edit_fp8_e4m3fn.safetensors": 2.5,
};

/** The guidance a mode starts at, which depends on the model that will run it.
 *
 * FLUX.2 [dev] uses one value for every job; [klein], a distilled 9B variant
 * of the same family, gets its own value rather than inheriting dev's. FLUX.1
 * is mode-scaled: dev needs ~3.5 to bind a text-only prompt, while Kontext
 * wants ~2.5 — at 3.5 it clings to the reference image and ignores the
 * instruction. Wan's 3.5 and Qwen's 2.5-4 are a different quantity that happens
 * to share the scale: a real CFG over a real negative branch, not FLUX's
 * distilled guidance embedding. Mirrors the backend's `_default_guidance`.
 * Resolves through `resolveFlux` so the guidance follows the model that will
 * actually run, not whichever one happens to sort first. */
// Every [klein] build — 9B or 4B, bf16 or any quant — is the same distilled model,
// with the same defaults. Mirrors the backend's `cat.is_klein`.
const KLEIN_GROUPS = ["flux2-klein-9b", "flux2-klein-4b"];
const isKlein = (m?: FluxModel) => KLEIN_GROUPS.includes(m?.group ?? "");

export function guidanceFor(op: GenOp, models: FluxModel[], picked = ""): number {
  const role = roleFor(op);
  const name = resolveFlux(picked, models, role);
  const pickedModel = models.find((m) => m.name === name);
  if (pickedModel?.family === "wan") return 3.5;
  // FLUX 3 Klein is guidance-distilled: a real cfg of 1 (no negative pass) is its
  // published setting, and raising it only costs time.
  if (pickedModel?.family === "flux3") return 1;
  if (pickedModel?.family === "qwen")
    return QWEN_CFG[pickedModel.base_name ?? pickedModel.name] ?? 4;
  if (pickedModel?.family === "flux2") {
    return isKlein(pickedModel) ? 3.5 : 2.5;
  }
  return op === "create" ? 3.5 : 2.5;
}

/** The step count a mode starts at, which depends on the model that will run it.
 *
 * Every model defaults to 20 except [klein] — a distilled 9B variant that, like
 * Wan's Lightning LoRA path, converges in far fewer steps — FLUX.2 [dev], which
 * wants more to hit its ceiling, FLUX 3 Klein (16, its published setting), and
 * the Qwen checkpoints, which each publish their own. Mirrors the backend's `_default_steps`; resolves through
 * `resolveFlux` for the same reason `guidanceFor` does. */
export function stepsFor(op: GenOp, models: FluxModel[], picked = ""): number {
  const name = resolveFlux(picked, models, roleFor(op));
  const pickedModel = models.find((m) => m.name === name);
  if (isKlein(pickedModel)) return 8;
  if (pickedModel?.family === "flux3") return 16;
  if (pickedModel?.family === "qwen")
    return QWEN_STEPS[pickedModel.base_name ?? pickedModel.name] ?? 50;
  if (pickedModel?.family === "flux2") return 35;
  return 20;
}
