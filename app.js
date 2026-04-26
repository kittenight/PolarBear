const petStage = document.querySelector("#petStage");
const bear = document.querySelector("#bear");
const bearLine = document.querySelector("#bearLine");
const furGlow = document.querySelector("#furGlow");
const petTrails = document.querySelector("#petTrails");
const heartBurst = document.querySelector("#heartBurst");
const cocoVideo = document.querySelector("#cocoVideo");

const sweetLines = [
  "嗯...再摸摸，Coco很喜欢。",
  "Coco蹭过来了，想再靠近你一点。",
  "这里被摸到的时候，Coco会偷偷撒娇。",
  "Coco眯起眼睛：今天也陪你。",
  "Coco在这里陪你一小会儿。",
  "Coco觉得你已经很努力了。",
];

let isPetting = false;
let lastPoint = null;
let petCount = 0;
let lastCuddleAt = 0;

petStage.addEventListener("pointerdown", (event) => {
  event.preventDefault();
  isPetting = true;
  petStage.setPointerCapture(event.pointerId);
  const point = getPoint(event);
  lastPoint = point;
  pet(point, true);
});

petStage.addEventListener("pointermove", (event) => {
  if (!isPetting) return;
  event.preventDefault();
  const point = getPoint(event);
  const distance = lastPoint ? Math.hypot(point.x - lastPoint.x, point.y - lastPoint.y) : 0;
  if (distance < 10) return;
  pet(point, false);
  createTrail(point, lastPoint);
  lastPoint = point;
});

petStage.addEventListener("pointerup", finishPetting);
petStage.addEventListener("pointercancel", finishPetting);
petStage.addEventListener("pointerleave", () => {
  if (isPetting) finishPetting();
});

bear.addEventListener("animationend", (event) => {
  if (event.animationName === "cuddle-body") {
    bear.classList.remove("is-cuddling");
  }
  if (event.animationName === "fur-glow") {
    bear.classList.remove("is-petting");
  }
});

function pet(point, isFirstTouch) {
  updateGlow(point);
  petCount += 1;

  const now = Date.now();
  if (isFirstTouch || now - lastCuddleAt > 1400 || petCount % 6 === 0) {
    cuddle(point);
    lastCuddleAt = now;
  }
}

function cuddle(point) {
  bear.classList.remove("is-cuddling");
  void bear.offsetWidth;
  bear.classList.add("is-cuddling");
  bearLine.textContent = pick(sweetLines);
  createHearts(point);
}

function updateGlow(point) {
  furGlow.style.setProperty("--pet-x", `${point.x}%`);
  furGlow.style.setProperty("--pet-y", `${point.y}%`);
  bear.classList.remove("is-petting");
  void bear.offsetWidth;
  bear.classList.add("is-petting");
}

function createTrail(point, previousPoint) {
  const trail = document.createElement("span");
  const angle = previousPoint ? Math.atan2(point.rawY - previousPoint.rawY, point.rawX - previousPoint.rawX) : 0;
  trail.className = "trail";
  trail.style.setProperty("--trail-x", `${point.x}%`);
  trail.style.setProperty("--trail-y", `${point.y}%`);
  trail.style.setProperty("--trail-angle", `${angle}rad`);
  petTrails.appendChild(trail);
  trail.addEventListener("animationend", () => trail.remove(), { once: true });
}

function createHearts(point) {
  const count = 3;
  for (let index = 0; index < count; index += 1) {
    const heart = document.createElement("span");
    heart.className = "heart";
    heart.textContent = "♥";
    heart.style.setProperty("--heart-x", `${point.x + (Math.random() - 0.5) * 10}%`);
    heart.style.setProperty("--heart-y", `${point.y - 8 + Math.random() * 6}%`);
    heart.style.setProperty("--heart-size", `${18 + Math.random() * 8}px`);
    heart.style.setProperty("--heart-drift", `${(Math.random() - 0.5) * 42}px`);
    heart.style.animationDelay = `${index * 70}ms`;
    heartBurst.appendChild(heart);
    heart.addEventListener("animationend", () => heart.remove(), { once: true });
  }
}

function finishPetting() {
  isPetting = false;
  lastPoint = null;
}

function getPoint(event) {
  const rect = petStage.getBoundingClientRect();
  const rawX = event.clientX - rect.left;
  const rawY = event.clientY - rect.top;
  return {
    rawX,
    rawY,
    x: (rawX / rect.width) * 100,
    y: (rawY / rect.height) * 100,
  };
}

function pick(list) {
  return list[Math.floor(Math.random() * list.length)];
}

// ============ 对话功能 ============

const API_BASE = 'http://localhost:5000';

// 聊天UI元素
const chatPanel = document.getElementById('chatPanel');
const chatToggle = document.getElementById('chatToggle');
const chatClose = document.getElementById('chatClose');
const chatMessages = document.getElementById('chatMessages');
const chatInput = document.getElementById('chatInput');
const btnVoice = document.getElementById('btnVoice');
const btnSend = document.getElementById('btnSend');

// 语音开关：true = 播放语音，false = 仅文字
let voiceEnabled = false;

function toggleVoiceSetting() {
  voiceEnabled = !voiceEnabled;
  const btn = document.getElementById('btnVoiceSetting');
  if (btn) {
    btn.textContent = voiceEnabled ? '🔊 语音开' : '🔇 语音关';
    btn.classList.toggle('is-active', voiceEnabled);
  }
  localStorage.setItem('coco_voice_enabled', voiceEnabled);
  console.log('[Coco] 语音已' + (voiceEnabled ? '开启' : '关闭'));
}

// 页面加载时恢复语音设置
if (localStorage.getItem('coco_voice_enabled') === 'true') {
  voiceEnabled = true;
}

// 录音相关
let mediaRecorder = null;
let audioChunks = [];
let browserVoices = [];

function refreshBrowserVoices() {
  if ('speechSynthesis' in window) {
    browserVoices = window.speechSynthesis.getVoices();
  }
}

refreshBrowserVoices();
if ('speechSynthesis' in window) {
  window.speechSynthesis.onvoiceschanged = refreshBrowserVoices;
}

// 切换聊天面板
chatToggle.addEventListener('click', () => {
  chatPanel.classList.add('is-open');
  chatToggle.style.display = 'none';
  chatInput.focus();
});

chatClose.addEventListener('click', () => {
  chatPanel.classList.remove('is-open');
  chatToggle.style.display = 'flex';
});

// 自动调整输入框高度
chatInput.addEventListener('input', () => {
  chatInput.style.height = 'auto';
  chatInput.style.height = Math.min(chatInput.scrollHeight, 100) + 'px';
});

// 发送消息
btnSend.addEventListener('click', sendMessage);
chatInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});

async function sendMessage() {
  const text = chatInput.value.trim();
  if (!text) return;
  
  // 添加用户消息
  addMessage('user', text);
  chatInput.value = '';
  chatInput.style.height = 'auto';
  
  // 显示正在输入
  showTyping();
  
  try {
    const response = await fetch(`${API_BASE}/api/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: text })
    });
    
    hideTyping();
    
    if (!response.ok) throw new Error('请求失败');
    
    const data = await response.json();
    addMessage('coco', data.text, data.audio_url && voiceEnabled ? `${API_BASE}${data.audio_url}` : null);
    handleCocoAction(data);
    
    // 自动播放语音（仅在语音开关开启时）
    if (voiceEnabled) {
      if (data.audio_url) {
        playAudio(`${API_BASE}${data.audio_url}`);
      } else {
        speakText(data.text);
      }
    }
  } catch (error) {
    hideTyping();
    addMessage('coco', '抱歉，我暂时无法回应。请确保后端服务器正在运行。');
    console.error('发送失败:', error);
  }
}

// 语音输入
btnVoice.addEventListener('click', toggleVoiceInput);

async function toggleVoiceInput() {
  if (mediaRecorder && mediaRecorder.state === 'recording') {
    stopRecording();
    return;
  }
  
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    mediaRecorder = new MediaRecorder(stream);
    audioChunks = [];
    
    mediaRecorder.ondataavailable = (e) => {
      audioChunks.push(e.data);
    };
    
    mediaRecorder.onstop = async () => {
      stream.getTracks().forEach(track => track.stop());
      await sendVoiceMessage();
    };
    
    mediaRecorder.start();
    btnVoice.classList.add('is-recording');
  } catch (error) {
    console.error('无法访问麦克风:', error);
    alert('请允许使用麦克风权限');
  }
}

function stopRecording() {
  if (mediaRecorder && mediaRecorder.state === 'recording') {
    mediaRecorder.stop();
    btnVoice.classList.remove('is-recording');
  }
}

async function sendVoiceMessage() {
  if (audioChunks.length === 0) return;
  
  const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
  
  // 显示用户语音消息
  const audioUrl = URL.createObjectURL(audioBlob);
  addMessage('user', '🎤 语音消息', audioUrl, true);
  
  showTyping();
  
  try {
    const formData = new FormData();
    formData.append('audio', audioBlob, 'recording.webm');
    
    const response = await fetch(`${API_BASE}/api/voice-chat`, {
      method: 'POST',
      body: formData
    });
    
    hideTyping();
    
    if (!response.ok) throw new Error('请求失败');
    
    const data = await response.json();
    
    // 显示Coco的回复
    addMessage('coco', data.text, data.audio_url && voiceEnabled ? `${API_BASE}${data.audio_url}` : null);
    handleCocoAction(data);
    
    // 自动播放语音（仅在语音开关开启时）
    if (voiceEnabled) {
      if (data.audio_url) {
        playAudio(`${API_BASE}${data.audio_url}`);
      } else {
        speakText(data.text);
      }
    }
    
  } catch (error) {
    hideTyping();
    addMessage('coco', '抱歉，我暂时无法回应。请确保后端服务器正在运行。');
    console.error('语音消息发送失败:', error);
  }
}

function addMessage(sender, text, audioUrl = null, isUserAudio = false) {
  const messageDiv = document.createElement('div');
  messageDiv.className = `message message-${sender === 'user' ? 'user' : 'coco'}`;
  
  let content = '';
  
  if (sender === 'coco') {
    content = `<div class="message-avatar">🐻</div>`;
  }
  
  content += `
    <div class="message-content">
      <p>${escapeHtml(text)}</p>
      ${audioUrl ? `
        <div class="message-audio">
          <audio controls src="${audioUrl}"></audio>
        </div>
      ` : ''}
    </div>
  `;
  
  if (sender === 'user') {
    content = `
      <div class="message-content">
        <p>${escapeHtml(text)}</p>
        ${audioUrl ? `
          <div class="message-audio">
            <audio controls src="${audioUrl}"></audio>
          </div>
        ` : ''}
      </div>
      <div class="message-avatar">😊</div>
    `;
  }
  
  messageDiv.innerHTML = content;
  chatMessages.appendChild(messageDiv);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

function showTyping() {
  const typingDiv = document.createElement('div');
  typingDiv.className = 'message message-coco';
  typingDiv.id = 'typingIndicator';
  typingDiv.innerHTML = `
    <div class="message-avatar">🐻</div>
    <div class="message-content">
      <div class="typing-indicator">
        <span></span><span></span><span></span>
      </div>
    </div>
  `;
  chatMessages.appendChild(typingDiv);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

function hideTyping() {
  const typing = document.getElementById('typingIndicator');
  if (typing) typing.remove();
}

function playAudio(url) {
  const audio = new Audio(url);
  btnSend.classList.add('is-playing');
  
  audio.onended = () => {
    btnSend.classList.remove('is-playing');
  };
  
  audio.onerror = () => {
    btnSend.classList.remove('is-playing');
  };
  
  audio.play().catch(e => console.log('自动播放被阻止:', e));
}

function speakText(text) {
  if (!('speechSynthesis' in window) || !text) return;

  const utterance = new SpeechSynthesisUtterance(text);
  utterance.lang = 'zh-CN';
  utterance.rate = 0.96;
  utterance.pitch = 1.45;

  const voice = pickCocoBrowserVoice();
  if (voice) {
    utterance.voice = voice;
  }

  btnSend.classList.add('is-playing');
  utterance.onend = () => btnSend.classList.remove('is-playing');
  utterance.onerror = () => btnSend.classList.remove('is-playing');

  window.speechSynthesis.cancel();
  window.speechSynthesis.speak(utterance);
}

function pickCocoBrowserVoice() {
  const voices = browserVoices.length ? browserVoices : window.speechSynthesis.getVoices();
  const zhVoices = voices.filter((voice) => voice.lang && voice.lang.toLowerCase().startsWith('zh'));
  const boyHints = ['yunxi', '云希', 'male', 'kangkang', 'yunjian', 'yunyang'];

  return (
    zhVoices.find((voice) => boyHints.some((hint) => voice.name.toLowerCase().includes(hint))) ||
    zhVoices[0] ||
    voices[0] ||
    null
  );
}

function handleCocoAction(data) {
  if (!data) return;

  if (data.text) {
    bearLine.textContent = data.text;
  }

  if (data.video_url) {
    playCocoVideo(`${API_BASE}${data.video_url}`);
    return;
  }

  if (data.action === 'hug' || data.action === 'calm_breath') {
    cuddle({ x: 50, y: 38, rawX: 0, rawY: 0 });
  }
}

function playCocoVideo(url) {
  if (!cocoVideo) return;
  cocoVideo.pause();
  cocoVideo.classList.remove('is-playing');
  cocoVideo.src = url;
  cocoVideo.currentTime = 0;
  cocoVideo.muted = true;
  cocoVideo.playsInline = true;
  cocoVideo.classList.add('is-playing');

  cocoVideo.onended = () => {
    cocoVideo.classList.remove('is-playing');
    cocoVideo.removeAttribute('src');
    cocoVideo.load();
  };

  cocoVideo.onerror = () => {
    cocoVideo.classList.remove('is-playing');
  };

  cocoVideo.play().catch((error) => {
    console.log('视频自动播放被阻止:', error);
    cocoVideo.classList.remove('is-playing');
  });
}

function escapeHtml(text) {
  const div = document.createElement('div');
  div.textContent = text;
  return div.innerHTML;
}
