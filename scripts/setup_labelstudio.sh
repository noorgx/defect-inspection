#!/usr/bin/env bash
# Label Studio 1.19+ creates new organisations with legacy API tokens off (personal access tokens instead). The startup user
# token (LABEL_STUDIO_USER_TOKEN) is a legacy token, so enable them for this organisation once.
set -euo pipefail
cd "$(dirname "$0")/.."
export MSYS_NO_PATHCONV=1
curl -sf --retry 40 --retry-all-errors --retry-delay 3 -o /dev/null http://localhost:8081/health
docker compose exec -T label-studio python /label-studio/label_studio/manage.py shell -c "
from jwt_auth.models import JWTSettings
from organizations.models import Organization
for org in Organization.objects.all():
    s, _ = JWTSettings.objects.get_or_create(organization=org)
    s.legacy_api_tokens_enabled = True
    s.save()
print('legacy tokens enabled for', Organization.objects.count(), 'organisation(s)')
"
