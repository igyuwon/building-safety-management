#!/usr/bin/env python3
"""HTTP Range 요청을 지원하는 개발용 정적 서버.

`python -m http.server`는 Range 헤더를 무시하고 항상 200 + 파일 전체를
돌려준다. 그래서 브라우저가 mp4의 특정 지점으로 seek을 하지 못하고,
팝업에서 currentTime을 40초로 옮겨도 첫 프레임에서 멈춘 것처럼 보인다
(139MB 4K 파일을 처음부터 순차로 받아야 하므로).

이 서버는 206 Partial Content를 제대로 응답해서 seek이 즉시 되게 한다.

  python3 serve.py            # 기본 8090 포트
  python3 serve.py 9000
"""
import http.server
import os
import re
import shutil
import sys

RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)$")


class _RangeFile:
    """copyfile(shutil.copyfileobj)이 지정한 길이만 읽고 멈추게 하는 래퍼.
    전체를 메모리에 올리지 않기 위해 파일 객체를 그대로 감싼다."""

    def __init__(self, fp, length):
        self.fp = fp
        self.remaining = length

    def read(self, size=-1):
        if self.remaining <= 0:
            return b""
        if size is None or size < 0 or size > self.remaining:
            size = self.remaining
        data = self.fp.read(size)
        self.remaining -= len(data)
        return data

    def close(self):
        self.fp.close()


class RangeHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keep-alive: 25개 타일이 동시에 붙으므로

    # 코드/설정 파일은 절대 캐시하지 않는다. 브라우저가 예전 app.js만 들고
    # 있으면 화면 문구가 detections.js와 어긋난 채로 남아 "고쳤는데 그대로"가
    # 된다. 영상(mp4)은 용량이 커서 캐시가 필요하므로 그대로 둔다.
    NO_CACHE_EXT = (".html", ".js", ".css", ".json")

    def end_headers(self):
        # 206으로 직접 응답하는 경로에서는 이미 넣었으므로 중복을 피한다.
        if not getattr(self, "_range_response", False):
            self.send_header("Accept-Ranges", "bytes")
        if self.path.split("?")[0].endswith(self.NO_CACHE_EXT):
            self.send_header("Cache-Control", "no-store, must-revalidate")
        super().end_headers()

    def send_head(self):
        self._range_response = False
        range_header = self.headers.get("Range")
        path = self.translate_path(self.path)
        if not range_header or os.path.isdir(path):
            return super().send_head()

        m = RANGE_RE.match(range_header.strip())
        if not m:
            return super().send_head()

        try:
            fp = open(path, "rb")
        except OSError:
            self.send_error(404, "File not found")
            return None

        size = os.fstat(fp.fileno()).st_size
        start_s, end_s = m.group(1), m.group(2)
        if start_s == "":
            # "bytes=-N" — 끝에서 N바이트 (moov atom이 뒤에 있는 파일에서 쓰인다)
            n = int(end_s or 0)
            start, end = max(0, size - n), size - 1
        else:
            start = int(start_s)
            end = int(end_s) if end_s else size - 1

        if start >= size:
            fp.close()
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None

        end = min(end, size - 1)
        length = end - start + 1

        self._range_response = True
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(length))
        self.end_headers()
        fp.seek(start)
        return _RangeFile(fp, length)

    def copyfile(self, source, outputfile):
        shutil.copyfileobj(source, outputfile)

    def log_message(self, fmt, *args):
        # 25개 타일이 각각 청크를 요청해 로그가 폭주하므로 에러만 남긴다.
        status = args[1] if len(args) > 1 else ""
        if str(status).startswith(("4", "5")):
            super().log_message(fmt, *args)


class Server(http.server.ThreadingHTTPServer):
    # 기본값 5로는 타일 20개가 한꺼번에 붙을 때 accept 대기열이 넘쳐
    # 연결이 거절된다(브라우저는 호스트당 6개씩 물고, 팝업까지 겹친다).
    request_queue_size = 128


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8090
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    server = Server(("", port), RangeHTTPRequestHandler)
    print(f"http://localhost:{port} 에서 서빙 중 (Range 지원). Ctrl+C로 종료.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n종료합니다.")


if __name__ == "__main__":
    main()
