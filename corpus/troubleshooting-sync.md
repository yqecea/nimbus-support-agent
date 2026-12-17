# Troubleshooting Sync and Storage Errors

## Common error codes

- NIM-403: permission denied. Ask the folder owner to add you to the folder or share link.
- NIM-413: upload is larger than the plan's single upload limit.
- NIM-429: API rate limit reached. Wait for the number of seconds in the Retry-After header.
- NIM-507: storage pool is full. Upgrade the plan, buy a storage add-on, or empty the trash.

## Storage is full

1. Empty the trash. Deleted files count toward storage until they are permanently removed from trash.
2. Check version history for large old versions.
3. Upgrade the plan or, on Team and Business, buy a 1 TB storage add-on for $10 per month.

## Sync conflicts

- When the same file is edited in two places while offline, Nimbus keeps both versions and adds a conflict copy with the suffix " (conflicted copy)".
- To force a resync, open Settings then Devices and choose Resync.
- Resetting the local cache removes local offline copies and downloads files again from the cloud.

## Still stuck

- If the error persists after a resync, contact support with the error code and the time it occurred.
