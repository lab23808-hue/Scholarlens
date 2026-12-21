/** @type {import('next').NextConfig} */
const API = process.env.SL_API_URL || "http://localhost:8000";

const nextConfig = {
  // 容器化（apps/web/Dockerfile）只复制 .next/standalone 运行
  output: "standalone",
  // rewrite 代理默认 30s 超时；上传解析（MinerU 云解析 + 入库）实测约 60s，超时会导致前端报错而 api 仍在后台完成
  experimental: { proxyTimeout: 10 * 60 * 1000 },
  async rewrites() {
    // 前端 /api/* 代理到 FastAPI，开发时避免 CORS。后端不在本机 8000 端口时设置 SL_API_URL。
    return [{ source: "/api/:path*", destination: `${API}/:path*` }];
  },
};
export default nextConfig;
