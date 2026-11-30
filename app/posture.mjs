const $ = (s) => document.querySelector(s);
const video = $("video"), canvas = $("canvas"), ctx = canvas.getContext("2d");
let current, audio = false, announced = new Set(), frame = 0;
const styleFor = grade => grade.toLowerCase();
function format(t) {
  return `${String(Math.floor(t/60)).padStart(2,"0")}:${(t%60).toFixed(2).padStart(5,"0")}`;
}
function say(text) {
  if (!audio || !("speechSynthesis" in window)) return;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = "ko-KR";
  speechSynthesis.speak(u);
}
function render() {
  if (!current) return;
  const t = video.currentTime, {samples, segments} = current.data;
  const exact = samples.reduce((best,row) => !best || Math.abs(row.t-t)<Math.abs(best.t-t) ? row : best,null);
  const row = exact && Math.abs(exact.t-t)<.18 ? exact : null;
  const box = video.getBoundingClientRect(), dpr = devicePixelRatio || 1;
  const w = Math.round(box.width*dpr), h = Math.round(box.height*dpr);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  ctx.clearRect(0,0,w,h);
  const event = segments.find(s => t>=s.start && t<=s.end+current.data.sampleInterval/2);
  $("#angle").textContent = Number.isFinite(row?.lean) ? `${Math.round(Math.abs(row.lean))}°${row.lean < 0 ? " 앞" : ""}` : "—";
  if ($("#overlay").checked && row?.line?.length===2 && video.videoWidth && video.videoHeight) {
    const [[x1,y1],[x2,y2]]=row.line;
    const scale = Math.min(w/video.videoWidth, h/video.videoHeight);
    const width = video.videoWidth*scale, height = video.videoHeight*scale;
    const x = (w-width)/2, y = (h-height)/2;
    ctx.strokeStyle = event ? "#ff997e" : "#d4fa82"; ctx.lineWidth = 3*dpr;
    ctx.beginPath();ctx.moveTo(x+x1*width,y+y1*height);ctx.lineTo(x+x2*width,y+y2*height);ctx.stroke();
    ctx.setLineDash([5*dpr,5*dpr]);ctx.strokeStyle="#f3f3ee";
    ctx.beginPath();ctx.moveTo(x+x2*width,y+y2*height);ctx.lineTo(x+x2*width,y+y1*height);ctx.stroke();ctx.setLineDash([]);
  }
  if (event && !video.paused && !video.seeking && !announced.has(event.start)) {
    announced.add(event.start);
    say(event.reason + " " + event.cue);
  }
}
function loop(){frame=0;render();if(!video.paused)frame=requestAnimationFrame(loop);}
video.addEventListener("play",()=>{ if(!frame)frame=requestAnimationFrame(loop); });
for(const name of ["loadedmetadata","seeked","pause"]) video.addEventListener(name,render);
video.addEventListener("error",()=>{$("#summary").textContent="이 브라우저에서 영상을 열 수 없습니다.";});
$("#overlay").addEventListener("change",render);
window.addEventListener("resize",render);
$("#audio").addEventListener("click",e=>{
  audio=!audio;e.currentTarget.textContent=audio?"음성 끄기":"음성 켜기";
  e.currentTarget.setAttribute("aria-pressed",String(audio));
  if(audio) say("자세 피드백 음성 안내를 켰어요.");
  else if ("speechSynthesis" in window) speechSynthesis.cancel();
});

function show(item) {
  const previousUrl = current?.videoUrl;
  current=item;announced=new Set();video.pause();video.src=item.videoUrl;
  if(previousUrl) URL.revokeObjectURL(previousUrl);
  const {grade,segments,peakAngle}=item.data;
  $("#grade").textContent=grade;$("#grade").className=styleFor(grade);
  $("#summary").textContent=grade==="BAD" ? `상체가 크게 젖혀진 구간 ${segments.length}개를 찾았어요.` :
    grade==="GOOD" ? `큰 상체 젖힘이 관찰되지 않았어요. 최대 뒤로 기울기 ${Math.round(peakAngle)}°.` :
    "관절이 충분히 보이지 않거나 측정값이 경계에 있어 판정을 보류했어요.";
  const list=$("#events");list.replaceChildren();
  if (!segments.length) {
    const note=document.createElement("p");
    note.textContent=grade==="GOOD"?"표시할 BAD 구간이 없어요.":"이유를 확인한 BAD 구간이 없어요.";
    list.append(note);
  }
  for(const segment of segments) {
    const card=document.createElement("article");card.className="event";
    const button=document.createElement("button");button.type="button";button.textContent=`${format(segment.start)}–${format(segment.end)} 보기`;
    button.addEventListener("click",()=>{
      const seek=()=>{if(current===item){video.pause();video.currentTime=segment.start;}};
      if(video.readyState) seek(); else video.addEventListener("loadedmetadata",seek,{once:true});
      say(segment.reason + " " + segment.cue);
    });
    const title=document.createElement("strong");title.textContent="상체가 크게 젖혀짐";
    const reason=document.createElement("p");reason.textContent=segment.reason;
    const measurement=document.createElement("p");measurement.className="measurement";
    measurement.textContent=`최대 ${Math.round(segment.peakAngle)}° · 시범 판정 기준 ${item.data.limit}°`;
    const cue=document.createElement("p");cue.className="cue";cue.textContent=segment.cue;
    card.append(button,document.createElement("br"),title,reason,measurement,cue);list.append(card);
  }
  render();
}
function isResult(data) {
  const timestamp = value => Number.isFinite(value) && value >= 0;
  const point = xy => Array.isArray(xy) && xy.length===2 && xy.every(n=>Number.isFinite(n) && n>=0 && n<=1);
  return data && ["GOOD","BAD","UNCERTAIN"].includes(data.grade)
    && Number.isFinite(data.limit) && Number.isFinite(data.sampleInterval) && data.sampleInterval>0
    && (Number.isFinite(data.peakAngle) || (data.peakAngle===null && data.grade==="UNCERTAIN"))
    && Array.isArray(data.samples) && data.samples.every(row=>row && timestamp(row.t)
      && (row.lean===null || Number.isFinite(row.lean)) && Array.isArray(row.line)
      && (row.line.length===0 || (row.line.length===2 && row.line.every(point))))
    && Array.isArray(data.segments) && data.segments.every(s=>s && timestamp(s.start) && timestamp(s.end)
      && s.start<=s.end && Number.isFinite(s.peakAngle) && typeof s.reason==="string" && typeof s.cue==="string");
}

$("#load-files").addEventListener("submit",async event=>{
  event.preventDefault();
  const [media]=$("#video-file").files, [result]=$("#result-file").files;
  if(!media || !result) return;
  try {
    const data=JSON.parse(await result.text());
    if(media!==$("#video-file").files[0] || result!==$("#result-file").files[0]) return;
    if(!isResult(data)) throw new Error("invalid analysis result");
    show({videoUrl:URL.createObjectURL(media),data});
  } catch { $("#summary").textContent="분석 결과를 열 수 없습니다. 같은 영상의 자세 분석 JSON을 선택하세요."; }
});
