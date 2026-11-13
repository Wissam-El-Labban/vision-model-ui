import { lazy, Suspense, useCallback, useEffect, useRef, useState } from "react";
import Sidebar from "./components/Sidebar";
import Chat from "./components/Chat";
import Composer from "./components/Composer";
import ImageBar from "./components/ImageBar";
import ContextMeter from "./components/ContextMeter";
import GenModelPill from "./components/GenModelPill";
import DocPills from "./components/DocPills";
import ResourceMeter from "./components/ResourceMeter";
// Lazily loaded: the studio pulls in three.js, which is bigger than the rest of
// the app put together. Nobody who isn't posing a figure should pay for it.
const PoseStudio = lazy(() => import("./components/PoseStudio"));
import {
  agentRun,
  attachJob,
  cancelJob,
  deleteChat,
  deleteMessage,
  enhancePrompt,
  generate,
  getAgentTools,
  isDocFile,
  getChat,
  getFit,
  getFluxModels,
  getModels,
  getPreprocessors,
  listChats,
  listRunningJobs,
  putChat,
  retryJob,
  streamChat,
  uploadImages,
  urlToDataUrl,
  type AgentHandlers,
  type ChatHandlers,
  type ChatRecord,
  type FluxModel,
  type FluxPreprocessor,
  type GenerateHandlers,
  type ModelDetail,
  type SystemFit,
  type TurnHandlers,
  type Usage,
} from "./api";
import { fileToDataUrl, flipDataUrl, isImageFile, resizeDataUrl, rotateDataUrl } from "./fileUtils";
import {
  agentModels,
  guidanceFor,
  imagesFor,
  modeFor,
  resolveFlux,
  roleFor,
  stepsFor,
} from "./flux";
import { buildOllamaContext } from "./chatContext";
import { useDocuments } from "./useDocuments";
import type {
  AgentStep,
  AgentTool,
  AgentToolId,
  ChatMessage,
  ChatSummary,
  ComposerMode,
  ControlMap,
  DocInfo,
  GenProgress,
  GenSettings,
  GenOp,
  EnhancerMode,
  JobKind,
  JobStatus,
  ThinkingDisplay,
} from "./types";

const DEFAULT_URL = "http://localhost:11434";

/** The chat to reopen after a reload. */
const CURRENT_CHAT_KEY = "currentChat";

/** One turn's view onto the last message: the handlers its events go to, what to
 *  show if the request itself fails, and how to settle the bubble once it ends. */
interface Turn<H> {
  on: H;
  fail: (message: string) => void;
  end: (status: JobStatus) => void;
}

/** A progress bar for a turn that has started but said nothing yet. */
function startingProgress(phase: string): GenProgress {
  return {
    phase,
    stage: "",
    frac: null,
    step: 0,
    total: 0,
    startedAt: Date.now(),
    updatedAt: Date.now(),
  };
}

/** Extract the sha256 hash from an image/thumb URL like /api/images/<hash>.png.
 *  The store keeps each image in its own format, so match any extension. */
function hashFromUrl(url: string): string {
  return (url.split("/").pop() || "").replace(/\.[a-z0-9]+$/i, "");
}

export default function App() {
  const [ollamaUrl, setOllamaUrl] = useState(
    () => localStorage.getItem("ollamaUrl") || DEFAULT_URL
  );
  const [models, setModels] = useState<{
    vision: string[];
    all: string[];
    agent: string[];
    details: ModelDetail[];
  }>({ vision: [], all: [], agent: [], details: [] });
  const [model, setModel] = useState(() => localStorage.getItem("model") || "");
  const [systemPrompt, setSystemPrompt] = useState("");
  const [systemImage, setSystemImage] = useState<string | null>(null);

  // Prompt enhancer settings (the composer's ✨ menu, Generate only). `enhancerModel` "" = auto-detect, same
  // fallback the manual ✨ button always used. `enhancerMode` gates whether that
  // rewrite also runs automatically before a generation, and whether it's shown.
  const [enhancerModel, setEnhancerModel] = useState(
    () => localStorage.getItem("enhancerModel") || ""
  );
  const [enhancerMode, setEnhancerMode] = useState<EnhancerMode>(
    () => (localStorage.getItem("enhancerMode") as EnhancerMode) || "off"
  );

  // Unload the Ollama model before every image (the ⚙️ menu in Generate and
  // Agent — both modes load FLUX beside an Ollama model). On by
  // default: keeping it loaded beside FLUX saves its reload, but on a tight GPU or
  // RAM budget the two evict each other and FLUX starts cold instead.
  const [unloadOllama, setUnloadOllama] = useState(
    () => localStorage.getItem("unloadOllama") !== "false"
  );

  // Thinking. One switch (sidebar) for Analyze chats, the prompt enhancer and agent
  // mode; off unless the user turns it on. `thinkingDisplay` decides whether the
  // reasoning itself is shown or just "Thinking…".
  const [thinking, setThinking] = useState(
    () => localStorage.getItem("thinking") === "true"
  );
  const [thinkingDisplay, setThinkingDisplay] = useState<ThinkingDisplay>(
    () => (localStorage.getItem("thinkingDisplay") as ThinkingDisplay) || "quiet"
  );

  // Image generation. `composerMode` picks analyze / generate / agent;
  // `fluxAvailable` reports whether the engine *and* a model are installed;
  // `gen` holds the tunable settings.
  const [composerMode, setComposerMode] = useState<ComposerMode>(
    () => (localStorage.getItem("composerMode") as ComposerMode) || "analyze"
  );
  const genMode = composerMode === "generate";
  const agentMode = composerMode === "agent";

  // Agent mode. `agentModel` is its own pick rather than the chat model's,
  // because the two lists differ: agent mode needs tools + vision, and the
  // model someone chats with is often smaller than that. `agentTools` is the
  // Tools menu; its catalog comes from the backend so the menu can't offer
  // something the backend won't run.
  const [agentModel, setAgentModel] = useState(
    () => localStorage.getItem("agentModel") || ""
  );
  // The agent's own image and video model picks ("" = each role's default),
  // from its ⚙️ menu. Not Generate's `gen.fluxModel`: that follows whichever tab
  // Generate was last on, so leaving it on 🎬 Animate sent the agent's image
  // tools to their defaults without saying so.
  const [agentImageModel, setAgentImageModel] = useState(
    () => localStorage.getItem("agentImageModel") || ""
  );
  const [agentVideoModel, setAgentVideoModel] = useState(
    () => localStorage.getItem("agentVideoModel") || ""
  );
  const [agentToolCatalog, setAgentToolCatalog] = useState<AgentTool[]>([]);
  const [agentTools, setAgentTools] = useState<AgentToolId[]>(() => {
    const saved = localStorage.getItem("agentTools");
    if (!saved) return [];  // replaced by the backend's defaults once they load
    try {
      return JSON.parse(saved) as AgentToolId[];
    } catch {
      return [];
    }
  });
  // Which generate workflow: create (txt2img/img2img), edit (instruction), or
  // compose (blend multiple reference images).
  const [genOp, setGenOp] = useState<GenOp>("create");
  const [fluxAvailable, setFluxAvailable] = useState(false);
  // Prompt enhancement. `enhanceTemplate` is the independent photoreal-template
  // toggle (in the composer's ✨ menu, see `PromptEnhancer`). `enhancing` guards the brief
  // async gap while the settings-level auto-enhancer runs before a generation
  // goes out. Verbose mode's rewrite isn't held in state here — it's attached
  // directly to the chat message it produced (`ChatMessage.enhancedPrompt`) by
  // `generateImage`, and rendered under that message, not in the composer.
  const [enhanceTemplate, setEnhanceTemplate] = useState(
    () => localStorage.getItem("enhanceTemplate") !== "false"
  );
  const [enhancing, setEnhancing] = useState(false);
  const [gen, setGen] = useState<GenSettings>({
    fluxModel: "", // "" = let the backend pick this mode's default
    steps: 20,
    guidance: 3.5, // retuned to the installed model — see `guidanceFor`
    strength: 0.6,
    width: 1024, // FLUX is trained at ~1 megapixel
    height: 1024,
    seed: "",
    // control. Depth alone by default: it's the map that carries the scene, so it's
    // the one that answers the pose the user couldn't get with words. The lock
    // starts off — it changes the output a lot, and it should be something the user
    // reaches for once the maps alone haven't landed the pose.
    controlKinds: ["depth"],
    structureLock: 1,
    studioSource: false,
    controlStrength: 1,
    cannyLow: 0.3,
    cannyHigh: 0.4,
  });
  // Installed image models. Refreshed after an install/removal so the composer's
  // picker stays in sync with the sidebar's Image Models panel.
  const [fluxModels, setFluxModels] = useState<FluxModel[]>([]);
  // Which control maps can be built. Refreshed alongside the model list, since
  // installing one is done in the same sidebar panel.
  const [preprocessors, setPreprocessors] = useState<FluxPreprocessor[]>([]);
  // Maps posed in the Pose Studio, held apart from the composer's attachments.
  // They're already control maps, not images to derive one from, and mixing the
  // two lists would make "is this the source or the map?" ambiguous per image.
  const [studioMaps, setStudioMaps] = useState<ControlMap[]>([]);
  // What those maps contain. Held separately because it isn't in the pixels the
  // enhancer is allowed to look at — a control map is the one image its brief
  // forbids describing, so the figure count has to arrive as a number.
  const [studioMeta, setStudioMeta] = useState<{ subjects: number; contact: boolean } | null>(
    null
  );
  const [studioOpen, setStudioOpen] = useState(false);
  // The model an "auto" pick (fluxModel === "") last resolved to, so its defaults
  // can follow it when an install/removal changes which model that is.
  const lastAutoFlux = useRef<string | null>(null);
  const refreshFlux = useCallback(() => {
    getPreprocessors()
      .then(setPreprocessors)
      .catch(() => {
        /* backend predates control preprocessors — the Control tab offers canny only */
      });
    getFluxModels()
      .then((r) => {
        setFluxAvailable(r.available);
        setFluxModels(r.models);
        // Steps/guidance defaults depend on which model will run, which we only
        // learn here. Set them on the first list, and again whenever an "auto"
        // pick now resolves to a different model (an install or removal changed
        // which one sorts first). Otherwise, a hand-tuned value is kept.
        if (r.models.length) {
          const auto = resolveFlux("", r.models, roleFor(genOp));
          if (auto !== lastAutoFlux.current) {
            const first = lastAutoFlux.current === null;
            lastAutoFlux.current = auto;
            setGen((g) =>
              first || g.fluxModel === ""
                ? {
                    ...g,
                    guidance: guidanceFor(genOp, r.models, g.fluxModel),
                    steps: stepsFor(genOp, r.models, g.fluxModel),
                  }
                : g
            );
          }
        }
      })
      .catch(() => {
        /* backend older / no model installed — generation stays hidden */
      });
  }, [genOp]);

  // Switching workflow retunes guidance, and drops the model pick only when that
  // model can't serve the new role — which on FLUX.2 is never, since one model
  // does every job. (On FLUX.1 the two modes draw from disjoint sets, so a create
  // pick genuinely can't edit.) Clearing it unconditionally used to silently swap
  // the model out from under an explicit choice while the picker still showed it.
  // Steps are left alone: they aren't role-dependent, so a hand-tuned value should
  // survive a tab switch.
  const changeOp = useCallback(
    (op: GenOp) => {
      setGenOp(op);
      setGen((g) => {
        const keep = fluxModels.some(
          (m) => m.name === g.fluxModel && m.roles.includes(roleFor(op))
        );
        const fluxModel = keep ? g.fluxModel : "";
        return {
          ...g,
          fluxModel,
          guidance: guidanceFor(op, fluxModels, fluxModel),
          // Steps aren't role-dependent for a given model, so a hand-tuned value
          // survives a tab switch — unless the switch forced the model itself to
          // change (`!keep`), in which case the new model's own default applies.
          steps: keep ? g.steps : stepsFor(op, fluxModels, fluxModel),
        };
      });
    },
    [fluxModels]
  );

  const [pinnedImages, setPinnedImages] = useState<string[]>([]);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [streaming, setStreaming] = useState(false);
  // Liveness of the in-flight turn. Separate from `streaming` because it carries
  // *when* the last backend event landed, which is the only thing that tells a
  // slow first-run model load apart from a wedged one.
  const [progress, setProgress] = useState<GenProgress | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [usage, setUsage] = useState<Usage | null>(null);
  // The turn this page is following in the open chat. Every turn runs as a job
  // on the backend, so dropping the fetch here only stops *watching* it — that is
  // what switching chats and reloading do. Stop is what cancels.
  const activeRef = useRef<{
    chatId: string;
    jobId: string | null;
    controller: AbortController;
  } | null>(null);
  // The open chat's last turn once it has ended, for Retry.
  const [lastJob, setLastJob] = useState<{
    chatId: string;
    id: string;
    kind: JobKind;
    status: JobStatus;
  } | null>(null);
  // Chats with a turn running on the backend, for the sidebar.
  const [runningChats, setRunningChats] = useState<Set<string>>(() => new Set());
  // Read at call time by `thinking` handlers, which can outlive a render.
  const thinkingDisplayRef = useRef(thinkingDisplay);
  thinkingDisplayRef.current = thinkingDisplay;

  // Persistence: one "current chat" whose id is minted up front; the DB row is
  // created lazily on the first send. `chatExists` gates metadata sync so we
  // never create empty, message-less chats.
  const [chats, setChats] = useState<ChatSummary[]>([]);
  const [currentChatId, setCurrentChatId] = useState<string>(() =>
    crypto.randomUUID()
  );
  // The same id, readable from a turn's handlers before React has re-rendered:
  // a turn writes to the screen only while its chat is the one open.
  const currentChatRef = useRef(currentChatId);
  const switchChat = useCallback((id: string) => {
    currentChatRef.current = id;
    setCurrentChatId(id);
  }, []);
  const [chatExists, setChatExists] = useState(false);
  // Which library documents this chat answers from. Saved with the chat (like its
  // pinned images), so each chat keeps its own selection.
  const [activeDocIds, setActiveDocIds] = useState<string[]>([]);
  // Whether those documents may also shape image/video prompts — the enhancer's
  // rewrite and the agent's tool prompts. Opt-in per chat: a manual or a paper
  // has nothing to add to a picture, and would only leak into it.
  const [docPrompts, setDocPrompts] = useState(false);
  const [docsOpen, setDocsOpen] = useState(false);
  // data-URL -> content hash, so re-sent pinned images aren't re-uploaded.
  const hashCache = useRef<Map<string, string>>(new Map());
  // True while the pinned Images panel is "focused" (clicked). Pasted images are
  // routed there instead of to the message composer while it's armed.
  const pasteToPinnedRef = useRef(false);
  const handleLockChange = useCallback((v: boolean) => {
    pasteToPinnedRef.current = v;
  }, []);

  /** Upload any not-yet-stored images and return their hashes (order-preserved). */
  const ensureHashes = useCallback(async (urls: string[]): Promise<string[]> => {
    return Promise.all(
      urls.map(async (url) => {
        const cached = hashCache.current.get(url);
        if (cached) return cached;
        const thumb = await resizeDataUrl(url, 64);
        const [hash] = await uploadImages([{ full: url, thumb }]);
        hashCache.current.set(url, hash);
        return hash;
      })
    );
  }, []);

  // data-URL -> its downscaled copy for the vision model. Chat sends images from
  // component state, which now holds originals, and a vision model tokenizes by
  // resolution — so a 12 MP photo would blow `context_size_for`'s ceiling. The
  // downscale belongs here, at the point of sending to the consumer that wants it,
  // rather than on the upload that everything else reads from.
  const ollamaCache = useRef<Map<string, string>>(new Map());
  const forOllama = useCallback(async (urls: string[]): Promise<string[]> => {
    return Promise.all(
      urls.map(async (url) => {
        const cached = ollamaCache.current.get(url);
        if (cached) return cached;
        const small = await resizeDataUrl(url, 1280);
        ollamaCache.current.set(url, small);
        return small;
      })
    );
  }, []);

  // Scanned PDF pages are read by a vision model: the chat model when it can see,
  // since it's the one most likely to be loaded already.
  const ocrModel = models.vision.includes(model) ? model : models.vision[0] ?? "";
  const docs = useDocuments(
    ollamaUrl,
    ocrModel,
    // A file dropped into a chat is meant for that chat.
    useCallback(
      (doc: DocInfo) =>
        setActiveDocIds((prev) => (prev.includes(doc.id) ? prev : [...prev, doc.id])),
      []
    ),
    useCallback((id: string) => setActiveDocIds((prev) => prev.filter((x) => x !== id)), [])
  );
  // Only ready documents go on the wire. The backend filters too; this keeps the
  // pill and the request agreeing about what "N docs" means.
  const readyDocIds = activeDocIds.filter((id) =>
    docs.library.documents.some((d) => d.id === id && d.status === "ready")
  );

  const refreshChats = useCallback(async () => {
    try {
      setChats(await listChats());
    } catch {
      /* leave the list as-is if the fetch fails */
    }
  }, []);

  /** Each file as a displayable data URL, in order. HEIC and other formats the
   *  browser can't show are converted by the backend; one that can't be read at
   *  all is dropped and named in the error banner instead of attaching broken. */
  async function readImages(list: File[]): Promise<string[]> {
    const results = await Promise.allSettled(list.map((f) => fileToDataUrl(f)));
    const failed = results.flatMap((r, i) => (r.status === "rejected" ? [list[i].name] : []));
    if (failed.length) setError(`Couldn't read image${failed.length > 1 ? "s" : ""}: ${failed.join(", ")}`);
    return results.flatMap((r) => (r.status === "fulfilled" ? [r.value] : []));
  }

  async function addPinned(files: FileList | File[]) {
    const docFiles = Array.from(files).filter(isDocFile);
    if (docFiles.length) docs.add(docFiles);
    const list = Array.from(files).filter(isImageFile);
    // Keep the original bytes. The backend caps and resamples once, with a better
    // filter, and hands each consumer the size it wants (`forOllama` below for the
    // vision model, full-res for FLUX) — so nothing degrades what we store.
    const urls = await readImages(list);
    setPinnedImages((prev) => [...prev, ...urls]);
  }
  function removePinned(i: number) {
    setPinnedImages((prev) => prev.filter((_, idx) => idx !== i));
  }
  async function rotatePinned(i: number) {
    const rotated = await rotateDataUrl(pinnedImages[i], 90);
    setPinnedImages((prev) => prev.map((img, idx) => (idx === i ? rotated : img)));
  }
  async function flipPinned(i: number) {
    const flipped = await flipDataUrl(pinnedImages[i]);
    setPinnedImages((prev) => prev.map((img, idx) => (idx === i ? flipped : img)));
  }

  // Persist settings.
  useEffect(() => localStorage.setItem("ollamaUrl", ollamaUrl), [ollamaUrl]);
  useEffect(() => localStorage.setItem("model", model), [model]);
  useEffect(() => localStorage.setItem("enhancerModel", enhancerModel), [enhancerModel]);
  useEffect(() => localStorage.setItem("enhancerMode", enhancerMode), [enhancerMode]);
  useEffect(() => localStorage.setItem("thinking", String(thinking)), [thinking]);
  useEffect(
    () => localStorage.setItem("unloadOllama", String(unloadOllama)),
    [unloadOllama]
  );
  useEffect(
    () => localStorage.setItem("thinkingDisplay", thinkingDisplay),
    [thinkingDisplay]
  );
  useEffect(
    () => localStorage.setItem("enhanceTemplate", String(enhanceTemplate)),
    [enhanceTemplate]
  );
  useEffect(() => localStorage.setItem("composerMode", composerMode), [composerMode]);
  // The mode is remembered across reloads, so it can outlive the thing that made
  // it reachable: uninstall the image models, or the only tool-capable model, and
  // the tab that would take you out of the mode is hidden or disabled. Fall back
  // rather than stranding the composer in a mode it can't submit from.
  useEffect(() => {
    if (composerMode === "analyze") return;
    if (!fluxAvailable) setComposerMode("analyze");
    else if (composerMode === "agent" && models.agent.length === 0) {
      setComposerMode("analyze");
    }
  }, [composerMode, fluxAvailable, models.agent]);
  useEffect(() => localStorage.setItem("agentModel", agentModel), [agentModel]);
  useEffect(
    () => localStorage.setItem("agentImageModel", agentImageModel),
    [agentImageModel]
  );
  useEffect(
    () => localStorage.setItem("agentVideoModel", agentVideoModel),
    [agentVideoModel]
  );
  useEffect(
    () => localStorage.setItem("agentTools", JSON.stringify(agentTools)),
    [agentTools]
  );

  // The agent's tool catalog, once. Static for the life of the backend, and the
  // defaults only apply to someone who has never opened the Tools menu — an
  // empty saved selection is a real choice (no tools = the agent can only talk).
  useEffect(() => {
    let cancelled = false;
    getAgentTools()
      .then(({ tools, defaults }) => {
        if (cancelled) return;
        setAgentToolCatalog(tools);
        if (localStorage.getItem("agentTools") === null) setAgentTools(defaults);
      })
      .catch(() => {
        /* agent mode stays unavailable; the tab explains why */
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const refreshModels = useCallback(async () => {
    try {
      const m = await getModels(ollamaUrl);
      setModels(m);
      setModel((cur) =>
        cur && m.vision.includes(cur) ? cur : m.vision[0] ?? cur
      );
      setAgentModel((cur) =>
        cur && m.agent.includes(cur) ? cur : m.agent[0] ?? ""
      );
      setError(null);
    } catch {
      setError(`Could not reach Ollama at ${ollamaUrl}`);
      setModels({ vision: [], all: [], agent: [], details: [] });
    }
  }, [ollamaUrl]);

  useEffect(() => {
    refreshModels();
  }, [refreshModels]);

  useEffect(() => {
    refreshChats();
  }, [refreshChats]);

  // Probe the image-generation backend once.
  useEffect(() => {
    refreshFlux();
  }, [refreshFlux]);

  // Keep an existing chat's metadata (model / system prompt / pinned + system
  // image) in sync as the user edits it, debounced. Skipped until the chat row
  // exists (created on first send) so we don't spawn empty chats.
  useEffect(() => {
    if (!chatExists) return;
    const t = setTimeout(async () => {
      try {
        const pinned_hashes = await ensureHashes(pinnedImages);
        const system_image_hash = systemImage
          ? (await ensureHashes([systemImage]))[0]
          : null;
        await putChat(currentChatId, {
          model,
          system_prompt: systemPrompt,
          pinned_hashes,
          system_image_hash,
          doc_ids: activeDocIds,
          doc_prompts: docPrompts,
        });
      } catch {
        /* non-fatal */
      }
    }, 500);
    return () => clearTimeout(t);
  }, [
    chatExists,
    currentChatId,
    model,
    systemPrompt,
    pinnedImages,
    systemImage,
    activeDocIds,
    docPrompts,
    ensureHashes,
  ]);

  /** Stop following the open chat's turn, without stopping the turn itself. */
  const detach = useCallback(() => {
    activeRef.current?.controller.abort();
    activeRef.current = null;
    setStreaming(false);
    setProgress(null);
    setLastJob(null);
  }, []);

  const newChat = useCallback(() => {
    detach();
    switchChat(crypto.randomUUID());
    localStorage.removeItem(CURRENT_CHAT_KEY);
    setChatExists(false);
    setMessages([]);
    setPinnedImages([]);
    setActiveDocIds([]);
    setDocPrompts(false);
    setSystemPrompt("");
    setSystemImage(null);
    setUsage(null);
    setError(null);
    setComposerText("");
    setComposerImages([]);
  }, [detach, switchChat]);

  // ------------------------------------------------------------------------- #
  // Turns. Each kind has one builder for the handlers that fill in its assistant
  // bubble, shared by the turn as it starts, the same turn followed again after a
  // reload, and a retry of it. A page that comes back replays the job's events
  // from the beginning, so the bubble is rebuilt exactly as it was built live.
  //
  // `alive` says whether the page is still following this turn. Once it isn't (the
  // user opened another chat), nothing may write to the screen: `messages` is
  // then another chat's, and "the last message" is somebody else's turn.
  // ------------------------------------------------------------------------- #
  const lastMessageWriter = useCallback(
    (alive: () => boolean) =>
      (patch: (m: ChatMessage) => Partial<ChatMessage>) => {
        if (!alive()) return;
        setMessages((prev) => {
          const next = [...prev];
          const last = next[next.length - 1];
          next[next.length - 1] = { ...last, ...patch(last) };
          return next;
        });
      },
    []
  );

  /** Reasoning tokens: shown in the bubble when verbose, else only named on the bar. */
  const thinkingHandler = useCallback(
    (alive: () => boolean, write: ReturnType<typeof lastMessageWriter>) =>
      (token: string) => {
        if (!alive()) return;
        if (thinkingDisplayRef.current === "verbose") {
          // The reasoning is its own liveness signal, like the answer.
          setProgress(null);
          write((m) => ({ thinking: (m.thinking ?? "") + token }));
        } else {
          setProgress((p) => p && { ...p, phase: "💭 Thinking…", updatedAt: Date.now() });
        }
      },
    []
  );

  const chatTurn = useCallback(
    (alive: () => boolean): Turn<ChatHandlers> => {
      const write = lastMessageWriter(alive);
      return {
        on: {
          onThinking: thinkingHandler(alive, write),
          onToken: (token) => {
            if (!alive()) return;
            setProgress(null);
            write((m) => ({ content: m.content + token }));
          },
          onUsage: (u) => alive() && setUsage(u),
          onSources: (found) => write(() => ({ sources: found })),
          onDocsError: (msg) => alive() && setError(msg),
          onError: (msg) => write((m) => ({ content: `${m.content || ""}\n\n⚠️ ${msg}` })),
        },
        fail: (msg) =>
          write((m) => ({ content: `${m.content}${m.content ? "\n\n" : ""}⚠️ ${msg}` })),
        end: (status) => {
          if (status === "cancelled")
            write((m) => (m.content.trim() ? {} : { content: "⏹ Stopped." }));
        },
      };
    },
    [lastMessageWriter, thinkingHandler]
  );

  const generateTurn = useCallback(
    (alive: () => boolean, icon: string, modelId: string): Turn<GenerateHandlers> => {
      const write = lastMessageWriter(alive);
      const setAssistant = (patch: Partial<ChatMessage>) => write(() => patch);
      // Starts as this client's prediction; the backend's echo replaces it.
      let resultLabel = modelId;
      let produced = false;
      // Control maps arrive one event at a time, before the image. Accumulated here
      // rather than read back off the message, because `setAssistant` is a state
      // update and the next map can land before it has applied.
      let controlMaps: ControlMap[] = [];
      return {
        on: {
          onStatus: (m) => {
            setAssistant({ content: `${icon} ${m}` });
            // A status line renames the job; it doesn't rewind it. The fraction
            // covers the whole graph, so it survives every phase change until the
            // job ends.
            if (alive())
              setProgress((p) => (p ? { ...p, phase: m, updatedAt: Date.now() } : p));
          },
          onProgress: ({ live, ...p }) => {
            setAssistant({
              content:
                p.step > 0
                  ? `${icon} ${p.stage}… step ${p.step}/${p.total} (${Math.round(p.frac * 100)}%)`
                  : `${icon} ${p.stage}… ${Math.round(p.frac * 100)}%`,
            });
            // Only a live update means the backend is still there, so only a live
            // update clears the stall clock — an estimate ticking through a silent
            // load looks identical to a wedged one, and must not vouch for it.
            if (alive())
              setProgress((cur) =>
                cur
                  ? { ...cur, ...p, updatedAt: live ? Date.now() : cur.updatedAt }
                  : cur
              );
          },
          onControlMap: async (m) => {
            // Fetched back as a data-URL like a generated image is, so a map can
            // be pinned and re-fed on the next roll without a round trip — that's
            // how you iterate on a prompt while holding one pose fixed.
            let url = m.url;
            try {
              url = await urlToDataUrl(m.url);
              hashCache.current.set(url, m.hash);
            } catch {
              /* fall back to the URL */
            }
            controlMaps = [...controlMaps, { kind: m.kind, url }];
            setAssistant({ controlMaps });
          },
          onImage: async (r) => {
            produced = true;
            // The store keeps each result in its own format, so take the URL the
            // backend built rather than assuming an extension here.
            const url = r.url || `/api/images/${r.hash}.png`;
            // The model the backend actually ran, which is the authoritative
            // answer — `modelId` above is only this client's prediction of it.
            if (r.model_label) resultLabel = r.model_label;

            if (r.kind === "video") {
              // Deliberately *not* urlToDataUrl'd. A 5s 720p clip is megabytes,
              // which is a lot to hold base64'd in state for every turn — and
              // `images` is data-URLs by convention, feeding a canvas resize
              // (`ensureHashes`), the pin panel and the vision model, none of
              // which can read a webm. Keeping video in its own field is what
              // stops it reaching them.
              hashCache.current.set(url, r.hash);
              setAssistant({ content: "", videos: [url], model: resultLabel });
            } else {
              // Load the stored image back as a data-URL for display + pin/reuse
              // parity, and seed the hash cache so it isn't re-uploaded.
              let resultDataUrl: string | null = null;
              try {
                resultDataUrl = await urlToDataUrl(url);
                hashCache.current.set(resultDataUrl, r.hash);
              } catch {
                /* fall back to the URL below */
              }
              setAssistant({
                content: "",
                images: [resultDataUrl ?? url],
                model: resultLabel,
              });
            }
            // Relabel the user turn too, so the pair on screen matches the one the
            // backend recorded — otherwise a fallback shows this client's guess
            // now and the model that really ran on reload.
            if (alive())
              setMessages((prev) =>
                prev.map((m, i) =>
                  i === prev.length - 2 && m.role === "user"
                    ? { ...m, model: resultLabel }
                    : m
                )
              );
          },
          onError: (msg) => setAssistant({ content: `⚠️ ${msg}` }),
        },
        fail: (msg) => setAssistant({ content: `⚠️ ${msg}` }),
        end: (status) => {
          if (status === "cancelled" && !produced) setAssistant({ content: "⏹ Stopped." });
        },
      };
    },
    [lastMessageWriter]
  );

  const agentTurn = useCallback(
    (alive: () => boolean): Turn<AgentHandlers> => {
      const write = lastMessageWriter(alive);
      const setAssistant = (patch: Partial<ChatMessage>) => write(() => patch);
      // Keyed by the backend's step index, not by arrival order: a call that
      // fails validation is reported before any call runs, so the two orders
      // differ and a chip would otherwise attach its progress to the wrong step.
      const steps = new Map<number, AgentStep>();
      const flush = () =>
        setAssistant({
          agentSteps: [...steps.entries()]
            .sort(([a], [b]) => a - b)
            .map(([, step]) => step),
        });
      const mark = (index: number, patch: Partial<AgentStep>) => {
        const current = steps.get(index);
        if (current) steps.set(index, { ...current, ...patch });
        flush();
      };
      let assistantText = "";
      const resultImages: string[] = [];
      const resultVideos: string[] = [];
      const warn = (msg: string) => {
        assistantText = `${assistantText}${assistantText ? "\n\n" : ""}⚠️ ${msg}`;
        setAssistant({ content: assistantText });
      };
      return {
        on: {
          onToken: (token) => {
            assistantText += token;
            setAssistant({ content: assistantText });
          },
          onSources: (sources) => setAssistant({ sources }),
          onDocsError: (msg) => alive() && setError(msg),
          onThinking: thinkingHandler(alive, write),
          onUsage: (u) => alive() && setUsage(u),
          onStatus: (m) =>
            alive() &&
            setProgress((p) => (p ? { ...p, phase: m, updatedAt: Date.now() } : p)),
          onProgress: ({ live, ...p }) =>
            alive() &&
            setProgress((cur) =>
              cur
                ? { ...cur, ...p, updatedAt: live ? Date.now() : cur.updatedAt }
                : cur
            ),
          onToolCall: ({ index, name, args }) => {
            steps.set(index, { name, args, state: "running" });
            flush();
          },
          onToolError: ({ index, name, message }) => {
            steps.set(index, {
              ...(steps.get(index) ?? { name, args: {} }),
              state: "error",
              message,
            });
            flush();
          },
          onImage: async (r, toolIndex) => {
            const url = r.url || `/api/images/${r.hash}.png`;
            if (r.kind === "video") {
              // Left as a URL, never a data-URL — see the same branch in
              // `generateTurn` for why video must not reach `images`.
              hashCache.current.set(url, r.hash);
              resultVideos.push(url);
              setAssistant({ videos: [...resultVideos] });
            } else {
              let dataUrl: string | null = null;
              try {
                dataUrl = await urlToDataUrl(url);
                hashCache.current.set(dataUrl, r.hash);
              } catch {
                /* fall back to the URL */
              }
              resultImages.push(dataUrl ?? url);
              setAssistant({ images: [...resultImages] });
            }
            if (toolIndex !== undefined) mark(toolIndex, { state: "done" });
          },
          onError: warn,
        },
        fail: warn,
        end: (status) => {
          // A step still "running" when the turn is over never will finish.
          for (const [index, step] of steps)
            if (step.state === "running")
              steps.set(index, { ...step, state: "error", message: "Stopped." });
          if (steps.size) flush();
          if (
            status === "cancelled" &&
            !assistantText.trim() &&
            !resultImages.length &&
            !resultVideos.length
          )
            setAssistant({ content: "⏹ Stopped." });
        },
      };
    },
    [lastMessageWriter, thinkingHandler]
  );

  /** The handlers for a turn of `kind` whose start this page didn't see. */
  const turnFor = useCallback(
    (kind: JobKind, model: string) =>
      (alive: () => boolean): TurnHandlers & { turn: Turn<unknown> } => {
        if (kind === "chat") {
          const turn = chatTurn(alive);
          return { kind, on: turn.on, turn };
        }
        if (kind === "generate") {
          const turn = generateTurn(alive, "🎨", model);
          return { kind, on: turn.on, turn };
        }
        const turn = agentTurn(alive);
        return { kind, on: turn.on, turn };
      },
    [chatTurn, generateTurn, agentTurn]
  );

  /** Follow one turn in `chatId` to its end: started here, come back to, or retried.
   *
   * `start` makes the request and reads the stream into the handlers it's given.
   * While it runs this is the open chat's turn — the composer shows Stop, and Stop
   * cancels the job it names. Opening another chat detaches it (see `detach`); the
   * job keeps running and the sidebar keeps showing it.
   */
  const follow = useCallback(
    async (
      chatId: string,
      build: (alive: () => boolean) => TurnHandlers & { turn: Turn<unknown> },
      start: (t: TurnHandlers, signal: AbortSignal) => Promise<void>
    ) => {
      activeRef.current?.controller.abort();
      const mine = { chatId, jobId: null as string | null, controller: new AbortController() };
      activeRef.current = mine;
      const alive = () =>
        !mine.controller.signal.aborted && currentChatRef.current === chatId;
      setStreaming(true);
      setLastJob(null);

      const built = build(alive);
      const { turn } = built;
      // An object, not a `let`: it's assigned from inside the handlers.
      const outcome: { status: JobStatus | null } = { status: null };
      const t = {
        kind: built.kind,
        on: {
          ...built.on,
          onJob: (id: string) => {
            mine.jobId = id;
            setRunningChats((prev) => new Set(prev).add(chatId));
          },
          onEnd: (status: JobStatus) => {
            outcome.status = status;
            turn.end(status);
          },
          onDeleted: () => {
            // Deleted from another tab while this one watched. This tab's own
            // delete detaches first, so it never gets here.
            if (!alive()) return;
            newChat();
            setError("That chat was deleted while it was working on a turn.");
          },
        },
      } as TurnHandlers;

      try {
        await start(t, mine.controller.signal);
      } catch (e) {
        if ((e as Error).name !== "AbortError" && alive()) turn.fail((e as Error).message);
      } finally {
        const watching = alive();
        if (activeRef.current === mine) activeRef.current = null;
        if (watching) {
          setStreaming(false);
          setProgress(null);
          const status = outcome.status;
          if (mine.jobId && status)
            setLastJob({ chatId, id: mine.jobId, kind: built.kind, status });
        }
        if (outcome.status) {
          setRunningChats((prev) => {
            const next = new Set(prev);
            next.delete(chatId);
            return next;
          });
          // The backend titles a chat after its first exchange.
          refreshChats();
        }
      }
    },
    [newChat, refreshChats]
  );

  const openChat = useCallback(
    async (id: string, quiet = false) => {
      try {
        detach();
        const d = await getChat(id);

        // Load images back into memory as data-URLs and pre-seed the hash cache
        // so they aren't re-uploaded on the next send. A missing file (e.g. one a
        // past GC removed) resolves to null so we can drop it instead of showing a
        // broken image or re-persisting a dead reference.
        const loadImg = async (url: string): Promise<string | null> => {
          try {
            const data = await urlToDataUrl(url);
            hashCache.current.set(data, hashFromUrl(url));
            return data;
          } catch {
            return null;
          }
        };
        const present = (arr: (string | null)[]) =>
          arr.filter((x): x is string => x !== null);
        // The store holds video under the same `images` list a still uses — it's one
        // content-addressed blob store and the hash doesn't say what it is. The URL's
        // extension does, and it's the only signal here. Split on it so `images`
        // stays "data-URLs of decodable images" on reload, exactly as it is live.
        const isVideoUrl = (url: string) => url.toLowerCase().endsWith(".webm");

        // Dropping missing pinned images here also self-heals the DB: the next
        // send re-persists the pinned set without them.
        const pinned = present(await Promise.all(d.pinned.map(loadImg)));
        const sysImg = d.system_image ? await loadImg(d.system_image) : null;
        const msgs: ChatMessage[] = await Promise.all(
          d.messages.map(async (m) => {
            const videos = m.images.filter(isVideoUrl);
            videos.forEach((url) => hashCache.current.set(url, hashFromUrl(url)));
            const images = present(
              await Promise.all(m.images.filter((u) => !isVideoUrl(u)).map(loadImg))
            );
            // Keep context-image positions stable (missing -> "") so the model's
            // "image N" references still line up; "" simply renders no thumbnail.
            const contextImages = (
              await Promise.all(m.context_images.map(loadImg))
            ).map((x) => x ?? "");
            return {
              id: m.id,
              role: m.role,
              content: m.content,
              model: m.model ?? undefined,
              images: images.length ? images : undefined,
              videos: videos.length ? videos : undefined,
              contextImages: contextImages.length ? contextImages : undefined,
              sources: m.sources?.length ? m.sources : undefined,
            };
          })
        );

        switchChat(d.id);
        setChatExists(true);
        setPinnedImages(pinned);
        setActiveDocIds(d.documents ?? []);
        setDocPrompts(!!d.doc_prompts);
        setSystemImage(sysImg);
        setSystemPrompt(d.system_prompt || "");
        if (d.model) setModel(d.model);
        setUsage(null);
        setError(null);
        setComposerText("");
        setComposerImages([]);

        const job = d.job;
        if (job?.status === "running") {
          // Still working: show the turn it's on, then replay its events onto a
          // fresh bubble and follow it live from there.
          const turnModel = msgs[msgs.length - 1]?.model ?? "";
          setMessages([
            ...msgs,
            {
              role: "assistant",
              content: job.kind === "generate" ? "🎨 Working…" : "",
              model: turnModel,
            },
          ]);
          setProgress(startingProgress("Working…"));
          follow(d.id, turnFor(job.kind, turnModel), (t, signal) =>
            attachJob(job.id, t, signal)
          );
        } else {
          setMessages(msgs);
          if (job) setLastJob({ chatId: d.id, id: job.id, kind: job.kind, status: job.status });
        }
      } catch {
        if (quiet) localStorage.removeItem(CURRENT_CHAT_KEY);
        else setError("Could not open that chat.");
      }
    },
    [detach, follow, switchChat, turnFor]
  );

  const removeChat = useCallback(
    async (id: string) => {
      // Stop watching first: the backend stops the chat's running turn as part of
      // the delete, and this page shouldn't report that as a failure.
      if (id === currentChatId) detach();
      try {
        await deleteChat(id);
      } catch {
        /* ignore */
      }
      if (localStorage.getItem(CURRENT_CHAT_KEY) === id) {
        localStorage.removeItem(CURRENT_CHAT_KEY);
      }
      setRunningChats((prev) => {
        const next = new Set(prev);
        next.delete(id);
        return next;
      });
      if (id === currentChatId) newChat();
      refreshChats();
    },
    [currentChatId, detach, newChat, refreshChats]
  );

  // Reopen the chat that was open before a reload — including one mid-turn, which
  // then picks up where the job has got to.
  useEffect(() => {
    const saved = localStorage.getItem(CURRENT_CHAT_KEY);
    if (saved) openChat(saved, true);
  }, []); // once, on load
  useEffect(() => {
    if (chatExists) localStorage.setItem(CURRENT_CHAT_KEY, currentChatId);
  }, [chatExists, currentChatId]);

  // Which chats are busy, for the sidebar. Polled because a turn can be started,
  // finish, or be deleted from another tab. A chat leaving the set has just
  // finished, which is when the backend titles it.
  useEffect(() => {
    let known = new Set<string>();
    const tick = async () => {
      try {
        const ids = new Set(
          (await listRunningJobs()).flatMap((j) => (j.chat_id ? [j.chat_id] : []))
        );
        const changed =
          ids.size !== known.size || [...ids].some((id) => !known.has(id));
        known = ids;
        if (changed) {
          setRunningChats(ids);
          refreshChats();
        }
      } catch {
        /* backend unreachable; try again next tick */
      }
    };
    tick();
    const timer = setInterval(tick, 3000);
    return () => clearInterval(timer);
  }, [refreshChats]);

  /** Record the chat's settings before a turn, so the backend has a row to write
   *  the turn into. Best-effort: losing the history is a smaller harm than
   *  refusing to answer. Returns whether the row is there. */
  const saveChat = useCallback(
    async (chatId: string, chatModel: string) => {
      try {
        await putChat(chatId, {
          model: chatModel,
          system_prompt: systemPrompt,
          pinned_hashes: await ensureHashes(pinnedImages),
          system_image_hash: systemImage ? (await ensureHashes([systemImage]))[0] : null,
          doc_ids: activeDocIds,
          doc_prompts: docPrompts,
        });
        setChatExists(true);
        return true;
      } catch (err) {
        console.error("putChat failed; this turn won't be recorded", err);
        return false;
      }
    },
    [systemPrompt, pinnedImages, systemImage, activeDocIds, docPrompts, ensureHashes]
  );

  const send = useCallback(
    async (text: string, images: string[]) => {
      if (!model) {
        setError("Select a vision model first.");
        return;
      }
      setError(null);

      const chatId = currentChatId;
      const userMsg: ChatMessage = { role: "user", content: text, images, model };
      const history = [...messages, userMsg];
      setMessages([...history, { role: "assistant", content: "", model }]);
      setStreaming(true);
      // Text has one silent stretch — Ollama loading the model before the first
      // token. The streamed text is its own liveness signal after that, so the
      // bar clears on first token rather than running the whole turn.
      // No fraction: Ollama reports nothing at all while it loads, so the bar shows
      // the phase and the clock rather than inventing a position for itself.
      setProgress(startingProgress(`Loading ${model}…`));

      // Every image the conversation has seen, consolidated onto the last message
      // and numbered — see `buildOllamaContext` for why both are necessary.
      const { merged, outImages } = await buildOllamaContext({
        history,
        pinnedImages,
        usage,
        forOllama,
      });
      // Record the manifest's ordered image list on the assistant turn so the UI
      // can resolve the model's "image N" references back to a thumbnail.
      setMessages((prev) => {
        const next = [...prev];
        const last = next[next.length - 1];
        if (last?.role === "assistant") {
          next[next.length - 1] = { ...last, contextImages: outImages };
        }
        return next;
      });

      // Build the request: optional system message (with persistent image) + history.
      const payload: ChatMessage[] = [];
      if (systemPrompt.trim()) {
        payload.push({
          role: "system",
          content: systemPrompt.trim(),
          images: systemImage ? await forOllama([systemImage]) : undefined,
        });
      }
      payload.push(...merged);

      await follow(
        chatId,
        (alive) => {
          const turn = chatTurn(alive);
          return { kind: "chat", on: turn.on, turn };
        },
        async (t, signal) => {
          // The backend writes both turns, from a job that outlives this page —
          // which is what lets a reload mid-answer find the question and the
          // answer, rather than neither.
          let record: ChatRecord | undefined;
          if (await saveChat(chatId, model)) {
            record = {
              chat_id: chatId,
              user_content: text,
              user_image_hashes: await ensureHashes(images),
              context_hashes: await ensureHashes(outImages),
              title_model: model,
            };
          }
          await streamChat(
            ollamaUrl,
            model,
            payload,
            t.on as ChatHandlers,
            signal,
            thinking,
            { ids: readyDocIds, query: text },
            record
          );
        }
      );
    },
    [
      messages,
      model,
      ollamaUrl,
      thinking,
      systemPrompt,
      systemImage,
      pinnedImages,
      usage,
      currentChatId,
      readyDocIds,
      ensureHashes,
      forOllama,
      follow,
      chatTurn,
      saveChat,
    ]
  );

  const generateImage = useCallback(
    // `prompt` is always what the user typed — it's what's shown in the chat
    // turn. `sendPrompt` is what actually goes to the backend: the same text,
    // unless the settings-level auto-enhancer rewrote it, in which case the chat
    // still shows the original while the rewrite does the generating.
    // `displayEnhanced` (Verbose mode only) is that same rewrite, attached to
    // the chat message so it renders underneath the user's prompt.
    // `displayThinking` is the enhancer's reasoning, when thinking is shown.
    async (
      prompt: string,
      op: GenOp,
      images: string[],
      sendPrompt = prompt,
      displayEnhanced: string | null = null,
      displayThinking: string | null = null
    ) => {
      // Which transformer this run will use. Resolved once, here: it names the
      // placeholder turn, and it's what goes on the wire — so what the composer
      // shows, what the chat says, and what the backend loads are all one value.
      // (The backend echoes back the model it actually used; that wins on arrival.)
      const fluxModel = resolveFlux(gen.fluxModel, fluxModels, roleFor(op));
      const modelId =
        fluxModels.find((m) => m.name === fluxModel)?.label || fluxModel || "FLUX";
      if (!fluxAvailable) {
        setError("FLUX isn't installed on this machine. Run ./run.sh to fetch the weights.");
        return;
      }
      setError(null);
      const chatId = currentChatId;

      // compose blends every reference image. edit takes the first image as the
      // scene being changed and the rest as subject references. create uses one
      // source image, and infers txt2img vs img2img from its presence.
      // animate takes one source image, like create's img2img, and no references.
      // control reads the first image as the structure source and the rest as
      // subject references — the same split edit uses, for the same reason: one
      // image says *how it is arranged*, the others say *what is in it*.
      //
      // With no control type selected, that first image is not a source to derive a
      // map from: it *is* the map. It goes to `control_map_hashes` instead, which is
      // both the re-roll path (pin the map the last run emitted) and how a skeleton
      // posed in Blender or PoseMy.Art gets in without being re-analysed.
      //
      // Studio maps were authored as maps too, so nothing is derived from them
      // either. What they leave open is what an *attachment* then means, and the
      // two answers produce completely different images: a subject reference lends
      // a face and clothing, while a scene is the photograph the figures are posed
      // into and survives the generation. `studioSource` is that choice.
      const isCompose = op === "compose";
      const isControl = op === "control";
      const usingStudio = isControl && studioMaps.length > 0;
      const studioScene = usingStudio && gen.studioSource && images.length > 0;
      const controlAsMap = isControl && !usingStudio && gen.controlKinds.length === 0;
      const initUrl =
        isCompose || controlAsMap || (usingStudio && !studioScene) ? null : images[0] ?? null;
      const mapUrls = usingStudio
        ? studioMaps.map((m) => m.url)
        : controlAsMap && images.length
          ? [images[0]]
          : [];
      const refUrls = isCompose
        ? images
        : usingStudio
          ? // With no scene, nothing is the source and every attachment describes
            // who is in the pose.
            studioScene
            ? images.slice(1)
            : images
          : op === "edit" || isControl
            ? images.slice(1)
            : [];
      // Shared with the prompt enhancer, so both brief the model on the same job.
      const mode = modeFor(op, images);
      // Every image the job conditions on, in the order the backend receives them.
      // edit has two kinds — the scene in `initUrl` and the subject references after
      // it — and showing only the first made the references invisible in the turn
      // that used them. compose has no init, so the spread covers it too.
      const conditioning = [...(initUrl ? [initUrl] : []), ...mapUrls, ...refUrls];
      const shownImages = conditioning.length ? conditioning : undefined;
      const icon = op === "animate" ? "🎬" : op === "control" ? "🕹️" : "🎨";

      // Show the prompt as a user turn, then an assistant placeholder we fill
      // with progress text and finally the generated image.
      const userMsg: ChatMessage = {
        role: "user",
        content: prompt,
        images: shownImages,
        model: modelId,
        enhancedPrompt: displayEnhanced ?? undefined,
        enhancerThinking: displayThinking ?? undefined,
      };
      setMessages((prev) => [
        ...prev,
        userMsg,
        { role: "assistant", content: `${icon} Preparing…`, model: modelId },
      ]);
      setProgress(startingProgress("Preparing…"));

      await follow(
        chatId,
        (alive) => {
          const turn = generateTurn(alive, icon, modelId);
          return { kind: "generate", on: turn.on, turn };
        },
        async (t, signal) => {
          const initHash = initUrl ? (await ensureHashes([initUrl]))[0] : null;
          const refHashes = refUrls.length ? await ensureHashes(refUrls) : [];
          const mapHashes = mapUrls.length ? await ensureHashes(mapUrls) : [];

          // Create the chat before sampling, so the backend has a row to record
          // the turns against — it writes them from a job that outlives this page.
          await saveChat(chatId, model || modelId);

          await generate(
            {
              mode,
              chat_id: chatId,
              flux_model: fluxModel || null,
              prompt: sendPrompt,
              // Only set when the two diverge, so a reloaded turn shows what the
              // user actually saw live rather than a rewrite they never typed.
              display_prompt: sendPrompt !== prompt ? prompt : null,
              init_image_hash: initHash,
              ref_image_hashes: refHashes,
              steps: gen.steps,
              guidance: gen.guidance,
              strength: gen.strength,
              // The static template is a fallback for an un-enhanced create prompt.
              // Wrapping it around a prompt the settings-level auto-enhancer already
              // rewrote would bury the rewrite's own framing inside a second,
              // blunter one.
              enhance: enhanceTemplate && sendPrompt === prompt,
              width: gen.width,
              height: gen.height,
              // Only sent for control, so no other mode's request changes shape. The
              // backend defaults every one of these, so omitting them is the same as
              // not knowing about them.
              ...(isControl
                ? {
                    // Studio maps are finished maps. With no scene photo there is
                    // no source to derive more from, and asking would just error;
                    // with one, derived maps stack with the studio's on the
                    // backend, which is how a photo's own depth joins the pose.
                    control_kinds: usingStudio && !studioScene ? [] : gen.controlKinds,
                    control_map_hashes: mapHashes,
                    structure_lock: gen.structureLock,
                    control_strength: gen.controlStrength,
                    canny_low: gen.cannyLow,
                    canny_high: gen.cannyHigh,
                  }
                : {}),
              seed: gen.seed ? parseInt(gen.seed, 10) : null,
              ollama_url: ollamaUrl,
              // Whichever model the next prompt will hit, so the backend can reload
              // it while this image is on screen rather than on the next send.
              // With the enhancer off, Generate uses no Ollama model at all, so
              // there's nothing to warm (warming the Analyze model would load a
              // model this mode never asked for).
              warm_model: (enhancerMode !== "off" && effectiveEnhanceModel) || null,
              unload_ollama: unloadOllama,
              // The backend names the chat after its first exchange. Use the model
              // that just wrote the prompt, never the Analyze pick: titling on that
              // would load it out of nowhere. null makes the backend title from
              // the prompt text without loading any model.
              title_model: (enhancerMode !== "off" && effectiveEnhanceModel) || null,
            },
            t.on as GenerateHandlers,
            signal
          );
        }
      );
    },
    [
      gen,
      enhanceTemplate,
      enhancerMode,
      enhancerModel,
      models,
      unloadOllama,
      fluxAvailable,
      fluxModels,
      model,
      ollamaUrl,
      currentChatId,
      studioMaps,
      ensureHashes,
      follow,
      generateTurn,
      saveChat,
    ]
  );

  /** One agent turn: the model decides, then whatever it decided on runs.
   *
   * The request half is `send`'s — the same conversation, the same consolidated
   * and numbered images — because the agent has to see what an analyze turn sees
   * before it can say which image it means. The response half is
   * `generateImage`'s: progress, results fetched back as data-URLs, and the turns
   * recorded by the backend thread rather than here, so a reload mid-generation
   * still finds the images.
   *
   * Unlike `generateImage`, status text does not go into the message body: the
   * body is the agent's own words, and overwriting them with "Loading the
   * model…" would throw away the only explanation of what it decided. The
   * progress bar and the step chips carry the state instead.
   */
  const runAgent = useCallback(
    async (text: string, images: string[]) => {
      if (!agentModel) {
        setError("Agent mode needs a tool-capable model. Install one first.");
        return;
      }
      setError(null);
      const chatId = currentChatId;

      const userMsg: ChatMessage = { role: "user", content: text, images, model: agentModel };
      const history = [...messages, userMsg];
      setMessages([...history, { role: "assistant", content: "", model: agentModel }]);
      setStreaming(true);
      setProgress(startingProgress(`Loading ${agentModel}…`));

      // `alwaysNumber` because the tool arguments are image numbers: with one
      // image analyze has nothing to disambiguate, but the agent still has to be
      // able to say "image 1".
      const { merged, outImages } = await buildOllamaContext({
        history,
        pinnedImages,
        usage,
        forOllama,
        alwaysNumber: true,
      });
      setMessages((prev) => {
        const next = [...prev];
        next[next.length - 1] = { ...next[next.length - 1], contextImages: outImages };
        return next;
      });

      const payload: ChatMessage[] = [];
      if (systemPrompt.trim()) {
        payload.push({
          role: "system",
          content: systemPrompt.trim(),
          images: systemImage ? await forOllama([systemImage]) : undefined,
        });
      }
      payload.push(...merged);

      await follow(
        chatId,
        (alive) => {
          const turn = agentTurn(alive);
          return { kind: "agent", on: turn.on, turn };
        },
        async (t, signal) => {
          const context_hashes = await ensureHashes(outImages);
          const attachment_hashes = await ensureHashes(images);

          // Before the run, for the same reason generateImage does it: the backend
          // writes both turns from a job that outlives this page, and it needs a
          // chat row to write them against.
          await saveChat(chatId, agentModel);

          await agentRun(
            {
              messages: payload,
              prompt: text,
              context_hashes,
              attachment_hashes,
              model: agentModel,
              enabled_tools: agentTools,
              flux_model: agentImageModel || null,
              video_model: agentVideoModel || null,
              // Left to the backend: Generate's steps and guidance are tuned to
              // Generate's model, and one agent turn can run an image model and
              // a video model, which want different values.
              steps: null,
              guidance: null,
              width: gen.width,
              height: gen.height,
              seed: gen.seed ? parseInt(gen.seed, 10) : null,
              ollama_url: ollamaUrl,
              chat_id: chatId,
              think: thinking,
              doc_ids: readyDocIds,
              doc_prompts: docPrompts,
              unload_ollama: unloadOllama,
              // The agent model is already loaded for this turn; titling on the
              // Analyze pick would load a third model.
              title_model: agentModel,
            },
            t.on as AgentHandlers,
            signal
          );
        }
      );
    },
    [
      agentModel,
      agentTools,
      agentImageModel,
      agentVideoModel,
      gen,
      model,
      ollamaUrl,
      thinking,
      unloadOllama,
      systemPrompt,
      systemImage,
      pinnedImages,
      messages,
      usage,
      currentChatId,
      docPrompts,
      readyDocIds,
      ensureHashes,
      forOllama,
      follow,
      agentTurn,
      saveChat,
    ]
  );

  /** Stop the open chat's turn — on the backend, not just on this page. */
  const stop = useCallback(() => {
    const active = activeRef.current;
    if (!active) return;
    // Before the backend has named the job there is nothing to cancel yet, only
    // a request still being prepared; dropping it is the stop.
    if (!active.jobId) active.controller.abort();
    else cancelJob(active.jobId).catch(() => active.controller.abort());
  }, []);

  // A question whose answer never got recorded: the backend restarted mid-turn,
  // taking the job (and its Retry) with it. All that can be done is ask again.
  const orphan =
    !streaming && !lastJob && messages.length > 0
      ? messages[messages.length - 1]
      : null;
  const orphanQuestion = orphan?.role === "user" && orphan.id ? orphan : null;

  /** Run the open chat's last turn again, in place of the one that failed. */
  const retry = useCallback(async () => {
    if (lastJob && lastJob.chatId === currentChatId) {
      const job = lastJob;
      const lastUser = messages.map((m) => m.role).lastIndexOf("user");
      if (lastUser < 0) return;
      const turnModel = messages[lastUser].model ?? "";
      setError(null);
      setMessages([
        ...messages.slice(0, lastUser + 1),
        {
          role: "assistant",
          content: job.kind === "generate" ? "🎨 Preparing…" : "",
          model: turnModel,
          // The same conversation goes back to the model, so its numbering holds.
          contextImages: messages[lastUser + 1]?.contextImages,
        },
      ]);
      setProgress(startingProgress("Retrying…"));
      await follow(job.chatId, turnFor(job.kind, turnModel), (t, signal) =>
        retryJob(job.id, t, signal)
      );
    } else if (orphanQuestion?.id) {
      // Back into the composer, for whichever mode it should go to.
      const q = orphanQuestion;
      try {
        await deleteMessage(currentChatId, q.id!);
      } catch {
        /* still worth asking again */
      }
      setMessages((prev) => prev.slice(0, -1));
      setComposerText(q.content);
      setComposerImages(q.images ?? []);
    }
  }, [lastJob, currentChatId, messages, orphanQuestion, follow, turnFor]);
  const retryable =
    !streaming &&
    ((lastJob?.chatId === currentChatId &&
      ["error", "cancelled", "partial"].includes(lastJob.status)) ||
      !!orphanQuestion);

  // Composer (full-width, bottom) state lives here so the input bar spans the
  // whole width — unobstructed by the left image panel.
  const [composerText, setComposerText] = useState("");
  const [composerImages, setComposerImages] = useState<string[]>([]);
  async function addComposerFiles(files: FileList | File[]) {
    // PDFs and text files go to the document library (and are ticked for this
    // chat once indexed); images attach to the message as before.
    const docFiles = Array.from(files).filter(isDocFile);
    if (docFiles.length) {
      setDocsOpen(true);
      docs.add(docFiles);
    }
    const list = Array.from(files).filter(isImageFile);
    if (list.length === 0) return;
    // Original bytes — these are FLUX's reference images. See `addPinned`.
    const urls = await readImages(list);
    setComposerImages((prev) => [...prev, ...urls]);
  }
  function removeComposerImage(i: number) {
    setComposerImages((prev) => prev.filter((_, idx) => idx !== i));
  }

  // Paste images (Ctrl+V) anywhere → attach to the current message, or to the
  // pinned panel when the cursor is over it. Text paste into inputs is untouched.
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const files = Array.from(e.clipboardData?.items ?? [])
        .filter((it) => it.kind === "file")
        .map((it) => it.getAsFile())
        .filter((f): f is File => !!f && isImageFile(f));
      if (files.length) {
        e.preventDefault();
        if (pasteToPinnedRef.current) addPinned(files);
        else addComposerFiles(files);
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, []);
  async function rotateComposerImage(i: number) {
    const rotated = await rotateDataUrl(composerImages[i], 90);
    setComposerImages((prev) => prev.map((img, idx) => (idx === i ? rotated : img)));
  }
  async function flipComposerImage(i: number) {
    const flipped = await flipDataUrl(composerImages[i]);
    setComposerImages((prev) => prev.map((img, idx) => (idx === i ? flipped : img)));
  }
  /** The Ollama model that will do the rewriting: the Settings pick if the user
   *  made one, else the one in use if it can see, else any vision model. ""
   *  means none is installed/picked — skip the call entirely. */
  const effectiveEnhanceModel =
    enhancerModel || (models.vision.includes(model) ? model : models.vision[0] || "");

  // Whether the models this mode would load are too much for the machine. Names
  // resolve the same way the header pills do, so the warning is about what will
  // actually run. A dismissal holds for that exact pick and that exact verdict.
  // Generate's Ollama model is the same one `generateImage` sends as
  // `warm_model`: the enhancer's while it's on, else the Analyze pick, which is
  // reloaded beside FLUX after each image. Leaving it out with the enhancer off
  // checked FLUX alone and missed the pair entirely.
  const fitChat = agentMode
    ? agentModel
    : genMode
      ? enhancerMode !== "off"
        ? effectiveEnhanceModel
        : model
      : model;
  const fitFlux = !fluxAvailable
    ? []
    : agentMode
      ? agentModels(
          agentTools.filter((t) => agentToolCatalog.find((c) => c.id === t)?.available ?? true),
          agentImageModel,
          agentVideoModel,
          fluxModels
        ).map((m) => m.name)
      : genMode
        ? [resolveFlux(gen.fluxModel, fluxModels, roleFor(genOp))].filter(Boolean)
        : [];
  const fitKey = JSON.stringify([fitChat, fitFlux]);
  const [fit, setFit] = useState<SystemFit | null>(null);
  const [fitDismissed, setFitDismissed] = useState(() => {
    try {
      return localStorage.getItem("fitDismissed") || "";
    } catch {
      return "";
    }
  });
  useEffect(() => {
    const [chat, flux] = JSON.parse(fitKey) as [string, string[]];
    if (!chat && !flux.length) {
      setFit(null);
      return;
    }
    let alive = true;
    getFit(ollamaUrl, chat, flux)
      .then((f) => alive && setFit(f))
      .catch(() => alive && setFit(null));
    return () => {
      alive = false;
    };
  }, [fitKey, ollamaUrl]);
  const fitShown =
    fit && (fit.level === "red" || fit.level === "amber") ? fit : null;
  // The unload setting is part of it: dismissing with it off shouldn't also hide
  // the banner's note about it once it's on.
  const fitId = fitShown
    ? fitKey + fitShown.messages.join("|") + (fitShown.pair ? `|unload=${unloadOllama}` : "")
    : "";
  const fitWarn = fit?.level === "red" ? fit.messages[0] : undefined;
  function dismissFit() {
    setFitDismissed(fitId);
    try {
      localStorage.setItem("fitDismissed", fitId);
    } catch {
      // a reload just shows it again
    }
  }

  /** Settings-level auto-enhance, run right before a generation goes out.
   *  Off: no-op. On/Verbose: rewrites with the picked vision model, reading
   *  whatever images the generation itself will condition on — `sendPrompt` is
   *  what actually goes to the backend either way. `displayEnhanced` is that
   *  same rewrite, but only in Verbose mode: the caller attaches it to the chat
   *  message so it renders underneath the user's own typed prompt, right in the
   *  chat window. On keeps the rewrite invisible — `displayEnhanced` is null.
   *  `displayThinking` is the model's reasoning, when thinking is on and set to
   *  verbose — independent of the enhancer's own On/Verbose choice.
   *  Fails soft: an unreachable Ollama, or no vision model picked/installed,
   *  just means the typed prompt goes out as-is (`/api/flux/enhance` has the
   *  same fallback contract). */
  async function maybeAutoEnhance(
    prompt: string,
    op: GenOp,
    images: string[]
  ): Promise<{
    sendPrompt: string;
    displayEnhanced: string | null;
    displayThinking: string | null;
  }> {
    const unchanged = { sendPrompt: prompt, displayEnhanced: null, displayThinking: null };
    if (enhancerMode === "off" || !effectiveEnhanceModel) return unchanged;
    const seen = imagesFor(op, images);
    const mode = modeFor(op, seen);
    try {
      const { prompt: rewritten, thinking: reasoning } = await enhancePrompt({
        prompt,
        mode,
        model: effectiveEnhanceModel,
        image_hashes: await ensureHashes(seen),
        ollama_url: ollamaUrl,
        think: thinking,
        doc_ids: docPrompts ? readyDocIds : [],
        doc_prompts: docPrompts,
        // Only meaningful for a studio pose; the backend ignores it elsewhere.
        ...(op === "control" && studioMaps.length > 0 && studioMeta ? studioMeta : {}),
      });
      if (rewritten && rewritten !== prompt) {
        return {
          sendPrompt: rewritten,
          displayEnhanced: enhancerMode === "verbose" ? rewritten : null,
          displayThinking: thinkingDisplay === "verbose" && reasoning ? reasoning : null,
        };
      }
    } catch {
      // Swallow — the typed prompt goes out unchanged below.
    }
    return unchanged;
  }

  async function submitComposer() {
    const trimmed = composerText.trim();
    if (agentMode) {
      // No per-op validation and no auto-enhance: deciding which workflow the
      // request needs, and writing the prompt for it, is the agent's whole job.
      // Attachments are plain attachments — the conversation's images arrive
      // through the same path analyze uses.
      if (!trimmed) return;
      runAgent(trimmed, composerImages);
    } else if (genMode) {
      if (!trimmed || enhancing) return; // a prompt is required to generate
      // Source images come from the message attachments, else the pinned panel.
      const attached = composerImages.length ? composerImages : pinnedImages;
      let op: GenOp;
      let imgs: string[];
      if (genOp === "animate") {
        // The one image becomes the video's first frame. `imagesFor` caps it at one:
        // Wan I2V has a single start frame, so a second would be dropped in silence.
        if (attached.length === 0) {
          setError("Animate needs a source image to bring to life (attach or pin one).");
          return;
        }
        op = "animate";
        imgs = imagesFor("animate", attached);
      } else if (genOp === "compose") {
        // Blend every available reference image (needs at least one).
        if (attached.length === 0) {
          setError("Combine needs at least one reference image (attach or pin some).");
          return;
        }
        op = "compose";
        imgs = attached;
      } else if (genOp === "edit") {
        // The first image is the one being edited; any others are references the
        // instruction can pull subjects from ("add the man from the second photo").
        if (attached.length === 0) {
          setError("Edit needs a source image to change (attach or pin one).");
          return;
        }
        op = "edit";
        imgs = attached;
      } else if (genOp === "control") {
        // Three ways in: a pose built in the studio, an image to derive maps from,
        // or a finished map attached directly. Only the middle one has a "source".
        if (studioMaps.length === 0) {
          if (attached.length === 0) {
            setError(
              "Control needs a pose. Open the Pose Studio to build one, or attach an image whose pose you want copied."
            );
            return;
          }
          if (gen.controlKinds.length === 0 && gen.structureLock < 1) {
            setError(
              "With no control type selected the attached image is used as a finished control map — there's no source image left to lock onto. Pick a control type, or set the structure lock back to 1."
            );
            return;
          }
        } else if (gen.structureLock < 1 && !(gen.studioSource && attached.length > 0)) {
          setError(
            "A studio pose on its own has no source image to lock onto — the maps are the whole signal. Attach the scene photo and tick “use it as the scene”, or set the structure lock back to 1."
          );
          return;
        }
        op = "control";
        imgs = attached;
      } else {
        // create: txt2img, or img2img from a single source image.
        op = "create";
        imgs = imagesFor("create", attached);
      }
      // Settings-level auto-enhance (if on) runs before the box is cleared
      // below. Verbose's rewrite rides along to `generateImage`, which attaches
      // it to the chat message it's about to create.
      setEnhancing(true);
      const { sendPrompt, displayEnhanced, displayThinking } = await maybeAutoEnhance(
        trimmed,
        op,
        imgs
      );
      setEnhancing(false);
      generateImage(trimmed, op, imgs, sendPrompt, displayEnhanced, displayThinking);
    } else {
      if (!trimmed && composerImages.length === 0) return;
      send(trimmed, composerImages);
    }
    setComposerText("");
    setComposerImages([]);
  }

  return (
    <div className="app">
      <Sidebar
        ollamaUrl={ollamaUrl}
        setOllamaUrl={setOllamaUrl}
        models={models}
        refreshModels={refreshModels}
        fluxModels={fluxModels}
        refreshFlux={refreshFlux}
        chats={chats}
        currentChatId={currentChatId}
        onNewChat={newChat}
        onOpenChat={openChat}
        onDeleteChat={removeChat}
        runningChats={runningChats}
        thinking={thinking}
        setThinking={setThinking}
        thinkingDisplay={thinkingDisplay}
        setThinkingDisplay={setThinkingDisplay}
        docs={docs}
        activeDocIds={activeDocIds}
        setActiveDocIds={setActiveDocIds}
        docPrompts={docPrompts}
        setDocPrompts={setDocPrompts}
        docsOpen={docsOpen}
        setDocsOpen={setDocsOpen}
        ocrModel={ocrModel}
      />
      <main className="main">
        <header className="topbar">
          <h1>👁️ Vision Model Chat</h1>
          <div className="topbar-actions">
            <ResourceMeter ollamaUrl={ollamaUrl} />
            {usage && <ContextMeter used={usage.used} numCtx={usage.num_ctx} />}
            {fluxAvailable && !agentMode && (
              <GenModelPill
                op={genOp}
                picked={gen.fluxModel}
                models={fluxModels}
                gen={gen}
                warn={genMode ? fitWarn : undefined}
              />
            )}
            {/* Agent mode: every model its switched-on tools could load — image,
                video, or both. Compact, since there can be several and the shared
                steps/cfg/seed would just repeat on each (they're in the tooltip). */}
            {fluxAvailable &&
              agentMode &&
              agentModels(
                agentTools.filter(
                  (t) => agentToolCatalog.find((c) => c.id === t)?.available ?? true
                ),
                agentImageModel,
                agentVideoModel,
                fluxModels
              ).map(({ op, name }) => (
                <GenModelPill
                  key={name}
                  op={op}
                  picked={name}
                  models={fluxModels}
                  gen={gen}
                  compact
                  warn={fitWarn}
                />
              ))}
            {/* Documents reach the model in Analyze and Agent, and in Generate
                only through the enhancer — and there only with the chat's
                "Prompts" tag on, which the pills lead with so it's always visible
                whether they will be read. */}
            {readyDocIds.length > 0 && (!genMode || enhancerMode !== "off") && (
              <DocPills
                docs={docs.library.documents.filter((d) => readyDocIds.includes(d.id))}
                onOpen={() => setDocsOpen(true)}
                onRemove={(id) => setActiveDocIds((prev) => prev.filter((x) => x !== id))}
                prompts={docPrompts}
                onTogglePrompts={() => setDocPrompts((v) => !v)}
              />
            )}
            {model && (
              <span
                className={`model-pill ${composerMode === "analyze" && fitWarn ? "warn" : ""}`}
                title={composerMode === "analyze" && fitWarn ? `⚠ ${fitWarn}` : undefined}
              >
                {composerMode === "analyze" && fitWarn && "⚠ "}
                {model}
              </span>
            )}
            {messages.length > 0 && (
              <button className="btn ghost" onClick={newChat}>
                ＋ New
              </button>
            )}
          </div>
        </header>
        {error && <div className="banner error">{error}</div>}
        {fitShown && fitId !== fitDismissed && (
          <div className={`banner fit ${fitShown.level === "red" ? "error" : "warn"}`}>
            <span>⚠</span>
            <ul>
              {fitShown.messages.map((m) => (
                <li key={m}>{m}</li>
              ))}
              {/* On every warning about the two models together, in the modes
                  that load both (Generate and Agent), with the switch right here.
                  Said honestly either way: where they can't share the GPU, the
                  backend unloads the vision model for each image regardless, so
                  there the line is the setting's state, not a fix. */}
              {fitShown.pair && (genMode || agentMode) && (
                <li>
                  💡 <strong>Unload vision model before generating</strong> is{" "}
                  {unloadOllama ? "on" : "off"}.{" "}
                  {fitShown.unload_helps
                    ? unloadOllama
                      ? "The two never share memory, so the vision model reloads after each image, which takes a little while."
                      : "Turning it on frees that memory for the image model — the vision model then reloads after each image, which takes a little while."
                    : "With these two it makes no difference: they can't share the GPU, so the vision model is unloaded for every image either way and reloads on your next prompt. It matters for smaller pairs that fit together."}{" "}
                  <button className="link-btn" onClick={() => setUnloadOllama(!unloadOllama)}>
                    Turn it {unloadOllama ? "off" : "on"}
                  </button>
                </li>
              )}
            </ul>
            <button onClick={dismissFit} title="Dismiss for this pick of models">
              ×
            </button>
          </div>
        )}
        <div className="workspace">
          <div className="work-row">
            <ImageBar
              images={pinnedImages}
              onAdd={addPinned}
              onRemove={removePinned}
              onRotate={rotatePinned}
              onFlip={flipPinned}
              onLockChange={handleLockChange}
            />
            <Chat
              messages={messages}
              streaming={streaming}
              progress={progress}
              disabled={composerMode === "analyze" && !model}
              onDropFiles={addComposerFiles}
              retry={
                retryable
                  ? orphanQuestion
                    ? {
                        label: "↻ Ask again",
                        title:
                          "No answer was saved for this question. Put it back in the composer to send again.",
                        onClick: retry,
                      }
                    : {
                        label: "↻ Retry",
                        title: "Run this turn again in place of this one",
                        onClick: retry,
                      }
                  : null
              }
            />
          </div>
          <Composer
            text={composerText}
            setText={setComposerText}
            images={composerImages}
            onAddFiles={addComposerFiles}
            onRemoveImage={removeComposerImage}
            onRotateImage={rotateComposerImage}
            onFlipImage={flipComposerImage}
            onSubmit={submitComposer}
            onStop={stop}
            streaming={streaming}
            disabled={!model}
            models={models}
            model={model}
            setModel={setModel}
            agentModel={agentModel}
            setAgentModel={setAgentModel}
            agentImageModel={agentImageModel}
            setAgentImageModel={setAgentImageModel}
            agentVideoModel={agentVideoModel}
            setAgentVideoModel={setAgentVideoModel}
            agentToolCatalog={agentToolCatalog}
            agentTools={agentTools}
            setAgentTools={setAgentTools}
            systemPrompt={systemPrompt}
            setSystemPrompt={setSystemPrompt}
            systemImage={systemImage}
            setSystemImage={setSystemImage}
            composerMode={composerMode}
            setComposerMode={setComposerMode}
            genOp={genOp}
            setGenOp={changeOp}
            fluxAvailable={fluxAvailable}
            fluxModels={fluxModels}
            gen={gen}
            setGen={setGen}
            enhancerModel={enhancerModel}
            setEnhancerModel={setEnhancerModel}
            effectiveEnhanceModel={effectiveEnhanceModel}
            enhancerMode={enhancerMode}
            setEnhancerMode={setEnhancerMode}
            enhanceTemplate={enhanceTemplate}
            setEnhanceTemplate={setEnhanceTemplate}
            unloadOllama={unloadOllama}
            setUnloadOllama={setUnloadOllama}
            fitWarn={fitWarn}
            enhancing={enhancing}
            thinking={thinking}
            pinnedCount={pinnedImages.length}
            pinnedInit={pinnedImages[0] ?? null}
            preprocessors={preprocessors}
            studioMaps={studioMaps}
            studioMeta={studioMeta}
            onOpenStudio={() => setStudioOpen(true)}
            onClearStudioMaps={() => {
              setStudioMaps([]);
              setStudioMeta(null);
            }}
          />
        </div>
      </main>
      {studioOpen && (
        <Suspense
          fallback={<div className="studio-backdrop"><div className="studio-loading">Loading the Pose Studio…</div></div>}
        >
          <PoseStudio
            onClose={() => setStudioOpen(false)}
            sceneImage={composerImages[0] ?? pinnedImages[0] ?? null}
            onUse={(maps, meta) => {
              setStudioMaps(maps);
              setStudioMeta(meta);
              // Posing is only meaningful in the Control tab, and arriving there
              // is what the user was doing — don't make them find the tab too.
              setComposerMode("generate");
              if (genOp !== "control") changeOp("control");
            }}
          />
        </Suspense>
      )}
    </div>
  );
}
