FROM python:3.13-slim
RUN pip install --upgrade pip

ARG INSTALL_RELEVANCE=false

RUN adduser --disabled-login --disabled-password bot
USER bot

WORKDIR /home/bot
COPY --chown=bot:bot ./bot/requirements.txt requirements.txt
COPY --chown=bot:bot ./bot/requirements-relevance.txt requirements-relevance.txt
RUN pip install --user -r requirements.txt \
  && if [ "$INSTALL_RELEVANCE" = "true" ]; then pip install --user -r requirements-relevance.txt; fi

WORKDIR /home
COPY --chown=bot:bot . .

WORKDIR /home/bot
CMD ["python", "-u", "main.py"]
