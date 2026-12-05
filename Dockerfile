FROM python:3.11-slim

# 本地复判台：仅需 Flask + NumPy；状态保存在进程内存中，无外部数据库。
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TZ=Asia/Shanghai \
    PORT=8000 \
    HOST=0.0.0.0

WORKDIR /app

# 先装依赖以利用 Docker 层缓存
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 再拷贝应用代码
COPY app ./app

EXPOSE 8000

HEALTHCHECK --interval=5s --timeout=3s --start-period=3s --retries=10 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=2).status == 200 else 1)"

# 单进程运行：Engine 内的两名额线程池必须是进程内全局唯一；
# 请勿在不改造为外部调度的情况下使用多 worker / 多副本。
CMD ["python", "-m", "app.web"]
