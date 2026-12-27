# Authentication

Nimbus authenticates callers with access tokens, refresh tokens, and service API keys.

## Access tokens

Access tokens expire after 900 seconds. Clients must send the access token in the Authorization header.

## Refresh tokens

Refresh tokens expire after 604800 seconds. Refresh tokens are single-use and rotate on every successful refresh.

## API keys

Service API keys use the prefix nimbus_live_ in production and nimbus_test_ in development.
