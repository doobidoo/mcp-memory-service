# Cloudflare authentication troubleshooting

For a new installation, start with [Cloudflare token setup](../cloudflare-setup.md#step-2-configure-api-token).
If a running service reports a missing setting, 401 or 403, check the environment
of the process that made the request.

## Check the service environment

Compare the [required settings](../cloudflare-setup.md#step-3-configure-environment-variables)
with the configuration used to launch the server. A terminal export does not
update a running server or a client launched independently. After changing a
token, restart the affected processes. Keep tokens out of logs and issue reports.

## Verify the token

Use the command for the [token owner](https://developers.cloudflare.com/fundamentals/api/get-started/account-owned-tokens/).
Run it from the server host with the same credentials.

**User token**, including a My Profile token restricted to one account

```bash
curl -sS -H "Authorization: Bearer $CLOUDFLARE_API_TOKEN" \
  https://api.cloudflare.com/client/v4/user/tokens/verify
```

**Account-owned token**

```bash
curl -sS -H "Authorization: Bearer $CLOUDFLARE_API_TOKEN" \
  "https://api.cloudflare.com/client/v4/accounts/$CLOUDFLARE_ACCOUNT_ID/tokens/verify"
```

Look for `success: true` and an `active` status. If verification fails, check
the endpoint, account ID, token value and expiration. If the token was
revoked or expired, replace it in each affected service.

## Check resource access

An active token can still lack access to the configured database. Test D1
with a read-only query.

```bash
curl -sS -H "Authorization: Bearer $CLOUDFLARE_API_TOKEN" \
  -H "Content-Type: application/json" \
  --data '{"sql":"SELECT 1"}' \
  "https://api.cloudflare.com/client/v4/accounts/$CLOUDFLARE_ACCOUNT_ID/d1/database/$CLOUDFLARE_D1_DATABASE_ID/query"
```

- If D1 rejects the request, check that the database belongs to the specified
  account and that the token includes that account.
- If D1 succeeds but storage or search fails, identify the failing service
  in the logs. Compare its [required permissions](../cloudflare-setup.md#step-2-configure-api-token)
  with the token and check the Vectorize index name and optional R2 bucket.
- For a 403 or a location restriction, compare the token's client IP filter
  with the server's actual outbound addresses. A change of network, proxy
  or IP family can cause a mismatch. Check IPv6 as well as IPv4.
