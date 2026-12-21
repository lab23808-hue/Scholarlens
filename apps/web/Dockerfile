# ScholarLens 前端镜像（Next.js 14，standalone 输出）
# 构建：docker build --build-arg SL_API_URL=http://api:8000 -t scholarlens-web:local apps/web
FROM node:20-alpine AS deps
WORKDIR /web
COPY package.json package-lock.json ./
COPY scripts ./scripts
RUN npm ci

FROM node:20-alpine AS builder
WORKDIR /web
ARG SL_API_URL=http://api:8000
ENV SL_API_URL=$SL_API_URL
ENV NEXT_TELEMETRY_DISABLED=1
COPY --from=deps /web/node_modules ./node_modules
COPY --from=deps /web/public ./public
COPY . .
RUN npm run build

FROM node:20-alpine AS runner
WORKDIR /web
ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    HOSTNAME=0.0.0.0 \
    PORT=3000
COPY --from=builder /web/public ./public
COPY --from=builder /web/.next/standalone ./
COPY --from=builder /web/.next/static ./.next/static

EXPOSE 3000
CMD ["node", "server.js"]
