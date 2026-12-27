# Rate limits

Nimbus applies request quotas per API key.

## Default quota

The default request quota is 120 requests per minute per API key.

## Burst

Burst capacity is 30 requests above the sustained quota.

## Headers

Responses include the X-RateLimit-Remaining header after every authenticated call.
