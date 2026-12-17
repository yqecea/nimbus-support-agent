# Nimbus API

## Access

- REST API access is included on Pro, Team, and Business plans.
- The Free plan does not include API access.
- Authentication uses personal access tokens or OAuth 2.0 with PKCE for third-party apps.

## Rate limits

- Standard endpoints allow 600 requests per minute per token.
- The bulk upload endpoint allows 60 requests per minute per token.
- Exceeding a limit returns HTTP 429 with a `Retry-After` header.
- Rate limits are enforced per token, not per account.

## Webhooks

- Webhook events include `file.created`, `file.deleted`, and `sharing.link_created`.
- Webhook payloads are signed with HMAC-SHA256 using the webhook secret.
- Failed webhook deliveries are retried 5 times with exponential backoff.

## Pagination

- List endpoints use cursor-based pagination with a default page size of 100 items and a maximum of 1000.
