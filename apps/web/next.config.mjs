/** @type {import('next').NextConfig} */
const API = process.env.SL_API_URL || "http://localhost:8000";

const nextConfig = {
  // 容器化（apps/web/Dockerfile）只复制 .next/standalone 运行
  output: "standalone",
  // rewrite 代理默认 30s 超时；上传解析（MinerU 云解析 + 入库）实测约 60s，超时会导致前端报错而 api 仍在后台完成
  experimental: { proxyTimeout: 10 * 60 * 1000 },
  // 关闭 gzip：Next 会对浏览器的 SSE 响应（Accept-Encoding: gzip）做压缩，压缩器会缓冲整个流
  // 直到结束才一次性吐出，导致问答变成“整段出现”而不是逐 token 流式（curl 不带 gzip 时看不出）。
  compress: false,
  async rewrites() {
    // 前端 /api/* 代理到 FastAPI，开发时避免 CORS。后端不在本机 8000 端口时设置 SL_API_URL。
    return [{ source: "/api/:path*", destination: `${API}/:path*` }];
  },
};
export default nextConfig;
