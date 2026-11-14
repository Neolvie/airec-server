FROM node:22-slim

WORKDIR /app
COPY package.json ./
RUN npm install --omit=dev

COPY server.js auth.js api.js ./
COPY public ./public

ENV UPLOAD_DIR=/data/incoming \
    TRANSCRIPTS_DIR=/data/transcripts \
    PORT=8080

EXPOSE 8080 8081
CMD ["node", "server.js"]
