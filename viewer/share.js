// Generates a vertical share poster (PNG data URL) with the scene preview and a
// scannable QR code so friends can long-press in WeChat to save or scan directly.

import { drawQR } from "./qr.js";

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("封面加载失败"));
    img.src = src;
  });
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, r);
  ctx.closePath();
}

function drawCover(ctx, img, x, y, w, h) {
  const ir = img.naturalWidth / img.naturalHeight;
  const br = w / h;
  let sx = 0, sy = 0, sw = img.naturalWidth, sh = img.naturalHeight;
  if (ir > br) {
    sw = sh * br;
    sx = (img.naturalWidth - sw) / 2;
  } else {
    sh = sw / br;
    sy = (img.naturalHeight - sh) / 2;
  }
  ctx.drawImage(img, sx, sy, sw, sh, x, y, w, h);
}

export async function buildSharePoster({ url, title, subtitle, previewSrc }) {
  const W = 900;
  const H = 1360;
  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");

  // Ambient backdrop from the scene preview.
  ctx.fillStyle = "#08090d";
  ctx.fillRect(0, 0, W, H);

  let img = null;
  if (previewSrc) {
    try {
      img = await loadImage(previewSrc);
    } catch {}
  }
  if (img) {
    ctx.save();
    ctx.filter = "blur(48px) saturate(1.25) brightness(0.42)";
    drawCover(ctx, img, -60, -60, W + 120, H + 120);
    ctx.restore();
  }

  // Subtle vertical dark gradient for text contrast.
  const grad = ctx.createLinearGradient(0, 0, 0, H);
  grad.addColorStop(0, "rgba(8, 9, 13, 0.25)");
  grad.addColorStop(0.65, "rgba(8, 9, 13, 0.35)");
  grad.addColorStop(1, "rgba(6, 7, 10, 0.88)");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, W, H);

  // Main hero preview card.
  const pad = 54;
  const cardX = pad;
  const cardY = 64;
  const cardW = W - pad * 2;
  const cardH = 920;

  ctx.save();
  ctx.shadowColor = "rgba(0, 0, 0, 0.55)";
  ctx.shadowBlur = 48;
  ctx.shadowOffsetY = 20;
  roundRect(ctx, cardX, cardY, cardW, cardH, 38);
  ctx.fillStyle = "#11131a";
  ctx.fill();
  ctx.restore();

  ctx.save();
  roundRect(ctx, cardX, cardY, cardW, cardH, 38);
  ctx.clip();
  if (img) drawCover(ctx, img, cardX, cardY, cardW, cardH);
  // Soft inner vignette at top for the badge.
  const topShade = ctx.createLinearGradient(0, cardY, 0, cardY + 180);
  topShade.addColorStop(0, "rgba(0, 0, 0, 0.45)");
  topShade.addColorStop(1, "rgba(0, 0, 0, 0)");
  ctx.fillStyle = topShade;
  ctx.fillRect(cardX, cardY, cardW, 180);
  ctx.restore();

  // Crisp glass border around the card.
  ctx.save();
  roundRect(ctx, cardX, cardY, cardW, cardH, 38);
  ctx.strokeStyle = "rgba(255, 255, 255, 0.18)";
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.restore();

  // Top-left "3D 立体空间" pill badge.
  const badgeX = cardX + 28;
  const badgeY = cardY + 28;
  ctx.save();
  roundRect(ctx, badgeX, badgeY, 214, 52, 26);
  ctx.fillStyle = "rgba(20, 22, 28, 0.62)";
  ctx.fill();
  ctx.strokeStyle = "rgba(255, 255, 255, 0.22)";
  ctx.lineWidth = 1.5;
  ctx.stroke();
  ctx.fillStyle = "rgba(255, 255, 255, 0.94)";
  ctx.font = '600 24px -apple-system, "PingFang SC", system-ui, sans-serif';
  ctx.textBaseline = "middle";
  ctx.fillText("3D 立体空间", badgeX + 42, badgeY + 27);
  ctx.restore();

  // Footer info + QR code box.
  const footY = cardY + cardH + 56;
  const qrBox = 248;
  const qrX = W - pad - qrBox;
  const qrY = footY;

  // White rounded QR container.
  ctx.save();
  ctx.shadowColor = "rgba(0, 0, 0, 0.45)";
  ctx.shadowBlur = 32;
  roundRect(ctx, qrX, qrY, qrBox, qrBox, 26);
  ctx.fillStyle = "#ffffff";
  ctx.fill();
  ctx.restore();

  ctx.save();
  roundRect(ctx, qrX, qrY, qrBox, qrBox, 26);
  ctx.clip();
  drawQR(ctx, url, qrX + 10, qrY + 10, qrBox - 20, "#111111", "#ffffff");
  ctx.restore();

  // Left text block.
  const textX = pad + 4;
  const maxTextW = qrX - textX - 36;
  ctx.textBaseline = "top";
  ctx.fillStyle = "rgba(255, 255, 255, 0.96)";
  ctx.font = '600 40px -apple-system, "PingFang SC", system-ui, sans-serif';
  const cleanTitle = (title || "3D 空间场景").slice(0, 24);
  ctx.fillText(cleanTitle, textX, footY + 16, maxTextW);

  ctx.fillStyle = "rgba(255, 255, 255, 0.72)";
  ctx.font = '400 25px -apple-system, "PingFang SC", system-ui, sans-serif';
  ctx.fillText(subtitle || "可交互 3D 高斯泼溅场景", textX, footY + 80, maxTextW);

  ctx.fillStyle = "rgba(255, 255, 255, 0.52)";
  ctx.font = '400 22px -apple-system, "PingFang SC", system-ui, sans-serif';
  ctx.fillText("微信长按识别二维码 · 免安装直达", textX, footY + 150, maxTextW);
  ctx.fillText("单指拖动环绕 · 晃动手机感受立体视差", textX, footY + 188, maxTextW);

  return canvas.toDataURL("image/png");
}
