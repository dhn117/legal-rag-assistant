ARG ELASTIC_VERSION=9.4.3

FROM docker.elastic.co/elasticsearch/elasticsearch:${ELASTIC_VERSION}

RUN bin/elasticsearch-plugin install \
    --batch \
    analysis-smartcn
