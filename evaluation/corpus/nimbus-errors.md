# Errors

Nimbus uses stable HTTP status codes for client and quota failures.

## Authentication errors

HTTP 401 is returned when the access token is missing or expired.

## Quota errors

HTTP 429 is returned when the request quota is exceeded. Clients should retry after the Retry-After header.

## Validation errors

HTTP 422 is returned when a deployment payload fails schema validation.
