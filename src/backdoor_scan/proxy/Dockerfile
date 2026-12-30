# The harness's egress proxy: the only way out of a scanner's network (section 5).
FROM python:3.12-alpine
COPY proxy.py /proxy.py
USER 65534:65534
EXPOSE 8080
ENTRYPOINT ["python", "-u", "/proxy.py"]
