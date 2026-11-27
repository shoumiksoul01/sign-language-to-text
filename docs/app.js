import { HandLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const VOTE = 7, HOLD_MS = 1000;
const $ = id => document.getElementById(id);
const view = $("view"), ctx = view.getContext("2d");
const video = document.createElement("video");
video.playsInline = true; video.muted = true;

let landmarker, session, inputName, probName, labels;
let votes = [], stable = null, stableSince = 0, locked = false, text = "";

const CONN = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];

function setText(t){ text = t; $("sentence").textContent = text; }
$("space").onclick = () => setText(text + " ");
$("back").onclick  = () => setText(text.slice(0,-1));
$("clear").onclick = () => setText("");

async function load(){
  $("status").textContent = "Loading models...";
  const fileset = await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
  landmarker = await HandLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" },
    runningMode: "VIDEO", numHands: 1, minHandDetectionConfidence: 0.2
  });
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.17.1/dist/";
  session = await ort.InferenceSession.create("model.onnx");
  inputName = session.inputNames[0];
  probName = session.outputNames.find(n => /prob/i.test(n)) || session.outputNames[1];
  labels = await (await fetch("labels.json")).json();
}

async function predict(lm){
  const f = new Float32Array(63);
  lm.forEach((p,i)=>{ f[i*3]=p.x; f[i*3+1]=p.y; f[i*3+2]=p.z; });
  const out = await session.run({ [inputName]: new ort.Tensor("float32", f, [1,63]) });
  const p = out[probName].data;
  let best = 0; for (let i=1;i<p.length;i++) if (p[i]>p[best]) best = i;
  return labels[best];
}

function vote(letter){
  votes.push(letter); if (votes.length > VOTE) votes.shift();
  const c = {}; votes.forEach(v => c[v] = (c[v]||0)+1);
  return Object.keys(c).sort((a,b)=>c[b]-c[a])[0];
}function draw(lm){
  ctx.strokeStyle = "#22c55e"; ctx.lineWidth = 2;
  CONN.forEach(([a,b]) => { ctx.beginPath(); ctx.moveTo(lm[a].x*view.width, lm[a].y*view.height); ctx.lineTo(lm[b].x*view.width, lm[b].y*view.height); ctx.stroke(); });
  ctx.fillStyle = "#ef4444";
  lm.forEach(p => { ctx.beginPath(); ctx.arc(p.x*view.width, p.y*view.height, 3, 0, 7); ctx.fill(); });
}

let lastTs = -1;
async function loop(){
  ctx.save(); ctx.translate(view.width,0); ctx.scale(-1,1);
  ctx.drawImage(video,0,0,view.width,view.height); ctx.restore();

  const now = performance.now();
  if (now !== lastTs) {
    const res = landmarker.detectForVideo(view, now); lastTs = now;
    if (res.landmarks.length) {
      const lm = res.landmarks[0];
      draw(lm);
      const smoothed = vote(await predict(lm));
      $("letter").textContent = smoothed;
      if (smoothed !== stable) { stable = smoothed; stableSince = now; locked = false; }
      const prog = locked ? 1 : Math.min((now - stableSince)/HOLD_MS, 1);
      $("hold").style.width = (prog*100)+"%";
      if (!locked && prog >= 1) { setText(text + stable); locked = true; }
    } else {
      votes = []; stable = null; locked = false;
      $("letter").textContent = "-"; $("hold").style.width = "0";
    }
  }
  requestAnimationFrame(loop);
}

$("start").onclick = async () => {
  $("start").disabled = true;
  try {
    await load();
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    video.srcObject = stream; await video.play();
    $("overlay").style.display = "none";
    $("status").textContent = "Running locally in your browser.";
    loop();
  } catch (e) {
    $("start").disabled = false;
    $("status").textContent = "Could not start: " + e.message;
  }
};