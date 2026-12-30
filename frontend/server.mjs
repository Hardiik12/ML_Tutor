import http from "node:http";

const port = Number(process.env.PORT || 3000);

const server = http.createServer((req, res) => {
  if (req.url === "/health") {
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ status: "ok", service: "frontend", version: "0.1.0" }));
    return;
  }

  res.writeHead(200, { "Content-Type": "text/plain; charset=utf-8" });
  res.end("ML Tutor Frontend Scaffold (SDP Project #42)\n");
});

server.listen(port, "0.0.0.0", () => {
  console.log(`Frontend scaffold listening on port ${port}`);
});
