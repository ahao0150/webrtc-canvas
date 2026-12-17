"use strict";

// 除信令和清理外，画面只走视频轨，方向指令只走 DataChannel。
window.createDriver = async function (board, palette, onAction, onError) {
  const response = await fetch("device");
  if (!response.ok) throw Error("设备查询失败");
  const device = (await response.json()).name.replace(/^NVIDIA GeForce /, "");
  const streamCanvas = document.createElement("canvas");
  streamCanvas.width = 640;
  streamCanvas.height = 664;
  const ctx = streamCanvas.getContext("2d", {alpha: false});
  let current, rev = 0;

  function draw() {
    ctx.drawImage(board, 0, 0);
    for (let i = 0; i < 32; i++) {
      const bit = ((rev >> (i % 16)) & 1) ^ (i >= 16);
      ctx.fillStyle = bit ? "#fff" : "#000";
      ctx.fillRect(i * 20, 640, 20, 24);
    }
  }

  function close(session = current) {
    if (!session) return;
    if (session === current) current = null;
    clearInterval(session.timer);
    session.stream.getTracks().forEach(t => t.stop());
    session.pc.close();
    if (session.id) {
      fetch("/end/" + session.id, {method: "POST", keepalive: true}).catch(() => {});
      session.id = null;
    }
  }

  async function start() {
    rev = 0;
    draw();
    const pc = new RTCPeerConnection({iceServers: []});
    const stream = streamCanvas.captureStream(20);
    const session = current = {pc, stream, timer: setInterval(draw, 50)};
    const channel = pc.createDataChannel("actions", {ordered: true});
    channel.onmessage = ({data}) => {
      if (session !== current || !rev) return;
      let action;
      try { action = JSON.parse(data); } catch { return; }
      if (action && action.rev === rev && action.type === "key" && Object.keys(action).length === 3)
        onAction(action);
    };
    channel.onclose = () => { if (session === current) onError("连接已断开，请重新启动模型"); };
    pc.onconnectionstatechange = () => {
      if (session === current && pc.connectionState === "failed") onError("WebRTC 连接失败");
    };
    const sender = pc.addTransceiver(stream.getVideoTracks()[0], {direction: "sendonly"}).sender;
    const params = sender.getParameters();
    params.degradationPreference = "maintain-resolution";
    await sender.setParameters(params);
    await pc.setLocalDescription(await pc.createOffer());
    const wait = () => new Promise(resolve => setTimeout(resolve, 30));
    for (let i = 0; i < 150 && pc.iceGatheringState !== "complete"; i++) {
      if (session !== current) return;
      await wait();
    }
    if (session !== current) return;
    if (pc.iceGatheringState !== "complete") throw Error("WebRTC 地址收集超时");
    const answer = await fetch("offer", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({sdp: pc.localDescription.sdp, type: "offer", batch: 40})});
    if (!answer.ok) throw Error("WebRTC 连接失败 · " + answer.status);
    const remote = await answer.json();
    session.id = remote.id;
    if (session !== current) return close(session);
    await pc.setRemoteDescription({sdp: remote.sdp, type: remote.type});
    for (let i = 0; i < 200 && channel.readyState !== "open"; i++) {
      if (session !== current) return;
      await wait();
    }
    if (channel.readyState !== "open") throw Error("WebRTC 连接超时");
  }

  return {
    label: "WebRTC · " + device,
    start, close,
    observe(value) {
      rev = value;
      if (current && rev) draw();
    }
  };
};
