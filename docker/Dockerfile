FROM python:3.8-slim

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        wget \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install Diamond (used for the sequence-similarity baseline and Pfam search)
RUN wget -q http://github.com/bbuchfink/diamond/releases/download/v2.0.2/diamond-linux64.tar.gz \
    && tar xzf diamond-linux64.tar.gz \
    && mv diamond /usr/bin/ \
    && rm diamond-linux64.tar.gz

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

COPY . /app

CMD ["/bin/bash"]
