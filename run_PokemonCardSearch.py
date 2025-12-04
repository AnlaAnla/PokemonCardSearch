import uvicorn
import socket

if __name__ == "__main__":
    ipv4 = socket.gethostbyname(socket.gethostname())
    port = 18082
    print(f"http://{ipv4}:{port}/docs")
    uvicorn.run("app.main:app", host="0.0.0.0", port=port)
